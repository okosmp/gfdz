#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Обучение модели ГФДЗ по вашим готовым шейпам.

Пары «растр + шейп» берутся из одной папки по имени файла:  имя.tif  +  имя.shp (или .gpkg).
Шейп — ваша оцифровка (поля GFDZ_N/type/угодье и т.п.; названия полей понимаются как в gfdz_qa.py).
Если --val не указан, последний по алфавиту колхоз откладывается сам — модель проверяется на нём же.

  python train.py --data папка_с_парами --out папка_модели --epochs 12
  python train.py --data ... --out ... --init model.pt --epochs 4     (дообучение вашей модели)
  python train.py --data ... --check                                  (только проверить пары, не учить)

Что внутри: те же входы, что при работе (2 канала: средняя плотность чернил и расширенная маска — код tile_inputs
из gfdz_local.py, поэтому обучение и расчёт видят растр одинаково), две цели — границы полигонов (BCE) и тип угодья
(CE с игнорированием неоднозначных пикселей). Плитки 512x512 м (256x256 пикселей), случайные каждую эпоху,
аугментация отражениями и поворотами на 90°. Лучшая модель по валидации пишется в <out>/model.pt — это готовый
файл для gfdz_local.py/gfdz_auto.py (обычный state_dict).
"""
import argparse, glob, json, math, os, random, sys, time
import numpy as np, torch, torch.nn.functional as Fn
import rasterio, geopandas as gpd, shapely
from rasterio.windows import Window
from rasterio.transform import Affine
from rasterio.features import rasterize
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gfdz_local import UNet2, tile_inputs, detect_ink, CL, NC, N, GROUND

NAME_FIELDS = ['gfdz_n', 'type', 'tip', 'тип', 'угодье', 'ugodie', 'class', 'klass', 'vid']


def find_pairs(data, exts=('.tif', '.tiff')):
    pairs = []
    for p in sorted(glob.glob(os.path.join(data, '*'))):
        if not p.lower().endswith(exts): continue
        stem = os.path.splitext(p)[0]
        shp = next((stem + e for e in ('.shp', '.gpkg') if os.path.exists(stem + e)), None)
        if shp: pairs.append((p, shp))
        else: print('  нет шейпа для', os.path.basename(p), flush=True)
    return pairs


def type_field(g):
    low = {c.lower(): c for c in g.columns}
    for n in NAME_FIELDS:
        if n in low: return low[n]
    return None


SYN = {'пастбище': 'Пастбища', 'сенокос': 'Сенокосы', 'залежи': 'Залежь', 'лесополосы': 'Защитные лесные насаждения',
       'мелиоративные системы': 'Мелиоративные системы и сооружения',
       'площади покрытые сельскохозяйственными лесами': 'Площади покрытые сельскохозяйственными лесами',
       'другие несельскохозяйственные угодья': 'Иные сельскохозяйственные земли', 'прочие земли': 'Иные сельскохозяйственные земли',
       'посторонние землепользователи': 'Посторонние землепользования', 'посторонние землепользования': 'Посторонние землепользования',
       'карьеры': 'Карьеры'}


def norm_tip(s):
    """название типа → класс модели; запятые, ё и лишние пробелы не мешают; «Удалить» отбрасывается"""
    import re
    s = re.sub(r'\s+', ' ', str(s)).strip().lower().replace('ё', 'е').replace(',', '')
    if s.startswith('удал'): return None
    if 'многолетними насаждениями' in s: return 'Многолетние насаждения'
    for c in CL:
        if re.sub(r'\s+', ' ', c.lower().replace('ё', 'е')).strip() == s: return c
    return SYN.get(s)


class Pair:
    """одна пара растр+шейп: держит открытый растр и геометрию, режет плитки как при работе"""
    def __init__(self, tif, shp, log=print, native=False):
        self.tif, self.shp = tif, shp
        self.src = rasterio.open(tif)
        if self.src.crs is None: raise RuntimeError('у растра нет СК: ' + tif)
        self.mx, self.inkzero = detect_ink(self.src)
        g = gpd.read_file(shp)
        if g.crs is None: raise RuntimeError('у шейпа нет СК: ' + shp)
        g = g.to_crs(self.src.crs)
        f = type_field(g)
        if f is None: raise RuntimeError('в шейпе нет поля типа угодья: ' + shp)
        g['_tip'] = g[f].map(norm_tip)
        bad = int(g['_tip'].isna().sum())
        if bad: log(f'  {os.path.basename(shp)}: {bad} полигонов с неизвестным типом — границы у них остаются, тип не учится')
        g = g[g.geometry.notna() & ~g.geometry.is_empty].copy()   # геометрию не выбрасываем: граница верна и без типа
        g['_k'] = g['_tip'].map({c: i for i, c in enumerate(CL)}).fillna(255).astype(int)   # 255 = тип неизвестен, учить нечему
        self.g = g
        self.bounds = self.src.bounds
        ax, ey = abs(self.src.transform.a), abs(self.src.transform.e)
        if self.src.crs.is_geographic:
            lat = math.radians((self.bounds.top + self.bounds.bottom) / 2)
            ax, ey = ax * 111320 * math.cos(lat), ey * 110574
        self.km = (self.src.width * ax / 1000, self.src.height * ey / 1000)
        if native:
            # native: плитка = 256 пикселей скана как есть, сетка целей — сетка растра (без апсемпла)
            self.w = self.h = N
        else:
            self.w = int(round(GROUND / (abs(self.src.transform.a) * 111320 * math.cos(math.radians((self.bounds.top + self.bounds.bottom) / 2)))) if self.src.crs.is_geographic else round(GROUND / abs(self.src.transform.a)))
            self.h = int(round(GROUND / (abs(self.src.transform.e) * 110574)) if self.src.crs.is_geographic else round(GROUND / abs(self.src.transform.e)))
            self.w = max(self.w, 32); self.h = max(self.h, 32)
        # позиции плиток только там, где есть оцифровка: иначе сеть учится «границ нет» на чужих/неоцифрованных
        # участках скана, хотя линии там нарисованы. Один раз считаем грубую сетку клеток по размеру плитки.
        self.area = shapely.union_all(self.g.geometry.values)
        cols = max(1, self.src.width // self.w); rows = max(1, self.src.height // self.h)
        try:
            m = rasterize([(self.area, 1)], out_shape=(rows, cols), transform=self.src.transform * Affine.scale(self.w, self.h), fill=0, all_touched=False)
        except Exception:
            m = np.ones((rows, cols), np.uint8)
        self.cells = np.argwhere(m > 0)
        if len(self.cells) == 0: self.cells = np.array([[0, 0]])
        self.rows, self.cols = rows, cols

    def tile(self, x0, y0, rng=None):
        """плитка: вход 2x256x256 и цели boundary/class"""
        X0, Y0 = self.src.xy(y0, x0, offset='ul')
        tgt = Affine.translation(X0, Y0) * Affine.scale(self.src.transform.a * self.w / N, self.src.transform.e * self.h / N)   # знаки как у растра: иначе цель зеркальна
        inp, ink = tile_inputs(self.src, x0, y0, self.w, self.h, self.mx, self.inkzero)
        if inp is None: return None
        box = shapely.geometry.box(X0 - abs(self.src.transform.a) * self.w / 2, Y0 - abs(self.src.transform.e) * self.h / 2,
                                   X0 + abs(self.src.transform.a) * self.w / 2, Y0 + abs(self.src.transform.e) * self.h / 2)
        sel = self.g[self.g.intersects(box)]
        if len(sel) == 0: return None
        b = rasterize([(geom.boundary, 1) for geom in sel.geometry], out_shape=(N, N), transform=tgt, fill=0, all_touched=True).astype(np.float32)
        b = ndi.binary_dilation(b > 0, iterations=1).astype(np.float32)          # граница толщиной ~2 пикселя
        c = rasterize([(geom, int(k)) for geom, k in zip(sel.geometry, sel._k) if k != 255], out_shape=(N, N), transform=tgt, fill=255, all_touched=False).astype(np.int64)
        c[ndi.binary_dilation(b > 0, iterations=1)] = 255                        # на самой границе тип неоднозначен
        if (b > 0).sum() < 8 or (c != 255).sum() < 64: return None                # почти пустая плитка
        if rng is not None:
            k = rng.integers(0, 4)
            if k: inp = np.rot90(inp, k, (1, 2)).copy(); b = np.rot90(b, k).copy(); c = np.rot90(c, k).copy()
            if rng.random() < 0.5: inp = inp[:, :, ::-1].copy(); b = b[:, ::-1].copy(); c = c[:, ::-1].copy()
            # выцветшая/жирная печать, размытие сканера, выпавшие пиксели — чтобы не бояться чужих сканов
            g = float(rng.uniform(0.7, 1.3))
            inp = np.clip((inp - 0.5) * g + 0.5 + float(rng.uniform(-0.08, 0.08)), 0, 1).astype(np.float32)
            if rng.random() < 0.25: inp = ndi.gaussian_filter(inp, (0, float(rng.uniform(0.3, 1.1)), float(rng.uniform(0.3, 1.1))))
            if rng.random() < 0.2:
                m = rng.random(inp.shape[1:]) < 0.01; inp[:, m] = 0
        return inp.astype(np.float32), b, c


def batch_of(pairs, rng, bs):
    xs, bs_, cs = [], [], []
    tries = 0
    while len(xs) < bs and tries < bs * 40:
        tries += 1
        p = pairs[rng.integers(0, len(pairs))]
        r, c = p.cells[rng.integers(0, len(p.cells))]   # клетка с оцифровкой
        x0 = c * p.w + rng.integers(0, p.w); y0 = r * p.h + rng.integers(0, p.h)
        x0 = int(min(max(x0, 0), max(p.src.width - p.w, 1))); y0 = int(min(max(y0, 0), max(p.src.height - p.h, 1)))
        t = p.tile(x0, y0, rng)
        if t is None: continue
        xs.append(t[0]); bs_.append(t[1]); cs.append(t[2])
    if not xs: return None
    return (torch.tensor(np.stack(xs), dtype=torch.float32), torch.tensor(np.stack(bs_), dtype=torch.float32),
            torch.tensor(np.stack(cs), dtype=torch.long))


def boundary_f1(pred, truth, tol=2):
    """F1 границ с допуском tol пикселей (как в отчётах: «точность/полнота границ»)"""
    P, Tt = pred > 0.5, truth > 0.5
    if not Tt.any() or not P.any(): return 0.0, 0.0, 0.0
    dt = ndi.distance_transform_edt(~Tt); dp = ndi.distance_transform_edt(~P)
    pre = float(((P & (dt <= tol)).sum()) / max(P.sum(), 1))    # доля предсказанных линий рядом с истинной
    rec = float(((Tt & (dp <= tol)).sum()) / max(Tt.sum(), 1))   # доля истинных линий, найденных предсказанием
    f1 = 2 * pre * rec / max(pre + rec, 1e-9)
    return pre, rec, f1


def dice_loss(logits, target, eps=1.0):
    """Dice по границам: тянет полноту там, где границы тонкие и их мало"""
    p = torch.sigmoid(logits)
    num = 2 * (p * target).sum(dim=(1, 2)) + eps
    den = p.sum(dim=(1, 2)) + target.sum(dim=(1, 2)) + eps
    return 1 - (num / den).mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=12); ap.add_argument('--init', default=None, help='с чего начать (ваш model.pt)')
    ap.add_argument('--val', default='', help='имена файлов через запятую, которые не участвуют в обучении')
    ap.add_argument('--tiles', type=int, default=300, help='плиток на эпоху')
    ap.add_argument('--batch', type=int, default=6); ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--threads', type=int, default=0); ap.add_argument('--device', default='auto')
    ap.add_argument('--class-weight', type=float, default=1.0, help='вес ошибки по типам относительно границ')
    ap.add_argument('--pos-weight', type=float, default=2.0, help='вес пропущенной границы (границ на карте мало)')
    ap.add_argument('--native', action='store_true', help='плитка = 256 пикселей скана (сетка = нативное разрешение, без апсемпла до 2 м)')
    ap.add_argument('--selfcheck', action='store_true', help='после обучения сверить с вашей оцифровкой на отложенных файлах')
    ap.add_argument('--check', action='store_true', help='только проверить пары и выйти')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    nth = a.threads if a.threads > 0 else max(1, (os.cpu_count() or 2) // 2); torch.set_num_threads(nth)
    dev = 'cuda' if (a.device in ('auto', 'cuda') and torch.cuda.is_available()) else 'cpu'
    log = open(os.path.join(a.out, 'train_log.txt'), 'a', encoding='utf-8')
    def say(s):
        print(s, flush=True); log.write(s + '\n'); log.flush()

    pairs = find_pairs(a.data)
    if not pairs: sys.exit('В папке %s нет пар «*.tif + *.shp» с одинаковым именем.' % a.data)
    val_names = {v.strip().lower() for v in a.val.split(',') if v.strip()}
    say('Найдено пар: %d' % len(pairs))
    _all = a.val.strip().lower() in ('none', 'all', 'все')
    if not val_names and len(pairs) >= 2 and not _all:
        av = os.path.splitext(os.path.basename(sorted(pairs)[-1][0]))[0]
        val_names = {av.lower()}; say('--val не указан: %s отложен, на нём будет проверка' % av)
    elif not val_names:
        say('Пара всего одна: отложить нечего, лучшую модель выберет loss (метрик на своих данных не будет)')
    tr, va = [], []
    for tif, shp in pairs:
        try:
            p = Pair(tif, shp, log=say, native=a.native)
        except Exception as e:
            say('  ПРОПУСК %s: %s' % (os.path.basename(tif), e)); continue
        (va if os.path.splitext(os.path.basename(tif))[0].lower() in val_names else tr).append(p)
        say('  %-28s полигонов %4d  %6.1f x %6.1f км  типов: %d' % (os.path.basename(tif)[:28], len(p.g),
            p.km[0], p.km[1], p.g._k.nunique()))
    if not tr: sys.exit('Не осталось ни одной пары для обучения.')
    say('Обучение: %d, проверка: %d' % (len(tr), len(va)))
    if a.check: say('Проверка пар закончена (--check).'); return

    model = UNet2().to(dev)
    if a.init and os.path.exists(a.init):
        model.load_state_dict(torch.load(a.init, map_location='cpu')); say('Начали с %s' % a.init)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(a.epochs, 1))
    rng = np.random.default_rng(0)
    best = -1e9   # без --val оценка = -loss (отрицательная), поэтому не -1.0
    say('Считаю на %s, потоков %d, эпох %d, по %d плиток' % (dev, nth, a.epochs, a.tiles))
    for ep in range(1, a.epochs + 1):
        model.train(); tl = tb = tc = 0.0; nb = 0; t0 = time.time()
        for _ in range(max(1, a.tiles // a.batch)):
            b = batch_of(tr, rng, a.batch)
            if b is None: continue
            x, yb, yc = [t.to(dev) for t in b]
            o = model(x)
            lb = Fn.binary_cross_entropy_with_logits(o[:, 0], yb, pos_weight=torch.tensor([a.pos_weight], device=dev))
            ld = dice_loss(o[:, 0], yb)
            lc = Fn.cross_entropy(o[:, 1:], yc, ignore_index=255)
            loss = lb + ld + a.class_weight * lc
            opt.zero_grad(); loss.backward(); opt.step()
            tl += float(loss.detach()); tb += float(lb.detach()); tc += float(lc.detach()); nb += 1
        sched.step(); nb = max(nb, 1)
        if va:
            model.eval(); vf = vp = vrec = vc = vn = 0.0
            with torch.no_grad():
                for _ in range(max(4, a.tiles // (a.batch * 6))):
                    b = batch_of(va, rng, a.batch)
                    if b is None: continue
                    x, yb, yc = [t.to(dev) for t in b]
                    o = model(x)
                    vf += Fn.binary_cross_entropy_with_logits(o[:, 0], yb).item(); vc += Fn.cross_entropy(o[:, 1:], yc, ignore_index=255).item()
                    pr = torch.sigmoid(o[:, 0]).cpu().numpy()
                    for i in range(pr.shape[0]):
                        p1, r1, _ = boundary_f1(pr[i], yb[i].cpu().numpy()); vp += p1; vrec += r1
                    vn += pr.shape[0]   # считаем по плиткам, а не по порциям
            vn = max(vn, 1); score = (2 * (vp / vn) * (vrec / vn) / max((vp / vn) + (vrec / vn), 1e-9))
            say('эпоха %2d/%d  loss %.4f (границы %.4f, типы %.4f)  |  проверка: BCE %.4f, CE %.4f, границы точн %.2f полн %.2f F1 %.2f  |  %.0f с'
                % (ep, a.epochs, tl / nb, tb / nb, tc / nb, vf / vn, vc / vn, vp / vn, vrec / vn, score, time.time() - t0))
        else:
            score = -float(tl); say('эпоха %2d/%d  loss %.4f (границы %.4f, типы %.4f)  |  %.0f с' % (ep, a.epochs, tl / nb, tb / nb, tc / nb, time.time() - t0))
        torch.save(model.state_dict(), os.path.join(a.out, 'model_last.pt'))
        if score > best:
            best = score; torch.save(model.state_dict(), os.path.join(a.out, 'model.pt')); say('  лучшая модель сохранена: model.pt')
    json.dump({'classes': CL, 'init': a.init, 'epochs': a.epochs, 'native': bool(a.native), 'pairs': [os.path.basename(p.tif) for p in tr],
               'val': [os.path.basename(p.tif) for p in va], 'best_score': best},
              open(os.path.join(a.out, 'model_meta.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    say('Готово. Модель: %s' % os.path.join(a.out, 'model.pt'))
    if a.selfcheck and va:
        import selfcheck as sc
        say('Сверка с оцифровкой на отложенных файлах:')
        sc.run(model.eval(), [(p.tif, p.shp) for p in va], dev, os.path.join(a.out, 'selfcheck'), log=say)


if __name__ == '__main__':
    main()

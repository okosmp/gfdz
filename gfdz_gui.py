#!/usr/bin/env python3
"""Окно для запуска инструмента ГФДЗ без командной строки.
Запуск: двойной щелчок по «Запуск.bat» (Windows) или  python gfdz_gui.py
"""
import os, sys, subprocess, threading, queue, tkinter as tk
from tkinter import ttk, filedialog, messagebox

HERE = os.path.dirname(os.path.abspath(__file__))
MODES = {
    'lines':  'Построить только линии реза',
    'auto':   'АВТОМАТИЧЕСКИ: растр -> готовый шейп (без правки линий)',
    'cut':    'Нарезать полигоны по МОИМ линиям (линии я уже поправил)',
    'qa':     'ПРОВЕРИТЬ готовый шейп по инструкции (и привести поля к схеме)',
    'train':  'ОБУЧИТЬ модель по готовым шейпам (папка с парами растр+шейп)',
}

LOADS = {'Щадящий (прохладно, медленнее) — рекомендуется': (0.5, 0.45), 'Обычный': (0.0, 0.8), 'Максимальный (компьютер будет греться)': (0.0, 1.0)}   # (доля ядер, duty)

def build_cmd(mode, raster, contour, out, lines, prev, kolhoz, mo, keep_all, load=None, device='auto', shp='', data='', epochs=12, init=''):
    py = sys.executable
    if mode == 'qa':
        cmd = [py, '-u', os.path.join(HERE, 'gfdz_qa.py'), '--shp', shp, '--out', out]
        if raster: cmd += ['--raster', raster]
        if kolhoz: cmd += ['--kolhoz', kolhoz]
        if mo: cmd += ['--mo', mo]
        return cmd
    if mode == 'train':
        cmd = [py, '-u', os.path.join(HERE, 'train.py'), '--data', data, '--out', out, '--epochs', str(epochs)]
        if init: cmd += ['--init', init]
        return cmd + ['--device', device]
    fr, duty = LOADS.get(load, (0.5, 0.45)); nc = os.cpu_count() or 2
    if mode == 'auto':
        cmd = [py, '-u', os.path.join(HERE, 'gfdz_auto.py'), '--raster', raster, '--contour', contour, '--out', out]
        if kolhoz: cmd += ['--kolhoz', kolhoz]
        if mo: cmd += ['--mo', mo]
        cmd += ['--threads', str(max(1, int(nc * (fr or 0.75)))), '--duty', str(duty), '--device', device]
        return cmd
    if mode == 'lines':
        cmd = [py, '-u', os.path.join(HERE, 'gfdz_local.py'), '--raster', raster, '--contour', contour, '--out', out, '--no-polygons']
        cmd += ['--threads', str(max(1, int(nc * (fr or 0.75)))), '--duty', str(duty), '--device', device]
    else:
        cmd = [py, '-u', os.path.join(HERE, 'cut_by_lines.py'), '--contour', contour, '--lines', lines, '--karta', prev, '--out', out]
        if kolhoz: cmd += ['--kolhoz', kolhoz]
        if mo: cmd += ['--mo', mo]
        if keep_all: cmd.append('--keep-all')
    return cmd

class App(tk.Tk):
    def __init__(self):
        super().__init__(); self.title('ГФДЗ: линии реза и полигоны'); self.geometry('820x640'); self.q = queue.Queue(); self.proc = None
        self.v = {k: tk.StringVar() for k in ('mode', 'raster', 'contour', 'out', 'lines', 'prev', 'kolhoz', 'mo', 'shp', 'data', 'epochs', 'init')}; self.v['mode'].set('auto'); self.v['epochs'].set('12'); self.keep = tk.BooleanVar(value=False); self.load = tk.StringVar(value=list(LOADS)[0]); self.dev = tk.StringVar(value='auto')
        f = ttk.Frame(self, padding=10); f.pack(fill='x')
        ttk.Label(f, text='Что построить:', font=('', 10, 'bold')).grid(row=0, column=0, sticky='w')
        for i, (k, t) in enumerate(MODES.items()):
            ttk.Radiobutton(f, text=t, value=k, variable=self.v['mode'], command=self.refresh).grid(row=i + 1, column=0, columnspan=3, sticky='w')
        self.rows = {}
        def row(r, key, label, kind):
            l = ttk.Label(f, text=label); e = ttk.Entry(f, textvariable=self.v[key], width=70); b = ttk.Button(f, text='Выбрать…', command=lambda: self.pick(key, kind)) if kind else None
            l.grid(row=r, column=0, sticky='w', pady=3); e.grid(row=r, column=1, padx=5); 
            if b: b.grid(row=r, column=2)
            self.rows[key] = (l, e, b)
        row(5, 'raster', 'Растр (.tif):', 'file_tif'); row(6, 'contour', 'Контур колхоза (.shp):', 'file_shp'); row(7, 'lines', 'Ваши линии реза (.shp / .gpkg / .gdb):', 'file_shp')
        row(8, 'prev', 'Папка прежнего результата (где karta_tipov.npz):', 'dir'); row(9, 'kolhoz', 'Колхоз (Kolhoz):', None); row(10, 'mo', 'Район (MO):', None); row(11, 'out', 'Куда сохранить результат (папка):', 'dir'); row(16, 'shp', 'Шейп для проверки (.shp):', 'file_shp')
        row(17, 'data', 'Папка с парами растр+шейп (для обучения):', 'dir')
        row(18, 'epochs', 'Эпох обучения (12 — обычно достаточно):', None)
        row(19, 'init', 'Продолжить с model.pt (необязательно):', 'file_pt')
        ttk.Button(f, text='Папка .gdb…', command=lambda: self.pick('lines', 'dir')).grid(row=7, column=3, padx=3)
        self.chk = ttk.Checkbutton(f, text='Не объединять соседние полигоны одного типа', variable=self.keep); self.chk.grid(row=12, column=0, columnspan=3, sticky='w')
        ttk.Label(f, text='Нагрузка на компьютер:').grid(row=13, column=0, sticky='w', pady=3); ttk.Combobox(f, textvariable=self.load, values=list(LOADS), state='readonly', width=60).grid(row=13, column=1, sticky='w', padx=5)
        ttk.Label(f, text='Где считать:').grid(row=14, column=0, sticky='w'); ttk.Combobox(f, textvariable=self.dev, values=['auto', 'cuda', 'cpu'], state='readonly', width=10).grid(row=14, column=1, sticky='w', padx=5)
        ttk.Label(f, text='auto = видеокарта NVIDIA (если есть torch с CUDA), иначе процессор').grid(row=15, column=1, sticky='w', padx=5)
        bf = ttk.Frame(self, padding=(10, 0)); bf.pack(fill='x')
        self.btn = ttk.Button(bf, text='Запустить', command=self.start); self.btn.pack(side='left'); ttk.Button(bf, text='Открыть папку результата', command=self.open_out).pack(side='left', padx=8)
        self.st = ttk.Label(bf, text=''); self.st.pack(side='left', padx=8)
        self.pb = ttk.Progressbar(self, mode='determinate', maximum=100); self.pb.pack(fill='x', padx=10, pady=(8, 0)); self.pl = ttk.Label(self, text=''); self.pl.pack(anchor='w', padx=10)
        self.log = tk.Text(self, height=14, wrap='word'); self.log.pack(fill='both', expand=True, padx=10, pady=10)
        self.refresh(); self.after(150, self.poll)

    def refresh(self):
        m = self.v['mode'].get()
        need = {'raster': m in ('lines', 'auto', 'qa'), 'contour': m in ('lines', 'auto', 'cut'), 'lines': m == 'cut', 'prev': m == 'cut', 'kolhoz': m in ('cut', 'qa', 'auto'), 'mo': m in ('cut', 'qa', 'auto'), 'shp': m == 'qa', 'data': m == 'train', 'epochs': m == 'train', 'init': m == 'train'}
        for k, on in need.items():
            for w in self.rows[k]:
                if w is not None: w.configure(state='normal' if on else 'disabled')
        self.chk.configure(state='normal' if m == 'cut' else 'disabled')

    def pick(self, key, kind):
        if kind == 'file_tif': p = filedialog.askopenfilename(title='Растр', filetypes=[('GeoTIFF', '*.tif *.tiff'), ('Все файлы', '*.*')])
        elif kind == 'file_shp': p = filedialog.askopenfilename(title='Шейпфайл', filetypes=[('Shapefile / GeoPackage', '*.shp *.gpkg'), ('Все файлы', '*.*')])
        elif kind == 'file_pt': p = filedialog.askopenfilename(title='Модель', filetypes=[('PyTorch', '*.pt *.pth'), ('Все файлы', '*.*')])
        else: p = filedialog.askdirectory(title='Папка')
        if p:
            self.v[key].set(p)
            if key == 'shp' and not self.v['out'].get(): self.v['out'].set(os.path.join(os.path.dirname(p), 'gfdz_qa_' + os.path.splitext(os.path.basename(p))[0][:30]))
            if key == 'raster' and not self.v['out'].get():   # по умолчанию рядом с растром, в новой папке
                self.v['out'].set(os.path.join(os.path.dirname(p), 'gfdz_result_' + os.path.splitext(os.path.basename(p))[0][:30]))

    def open_out(self):
        o = self.v['out'].get()
        if o and os.path.isdir(o):
            if sys.platform.startswith('win'): os.startfile(o)
            elif sys.platform == 'darwin': subprocess.Popen(['open', o])
            else: subprocess.Popen(['xdg-open', o])
        else: messagebox.showinfo('Папка', 'Папки результата пока нет.')

    def start(self):
        m = self.v['mode'].get(); g = {k: v.get().strip() for k, v in self.v.items()}
        need = ['out'] + {'qa': ['shp'], 'train': ['data'], 'cut': ['contour', 'lines', 'prev']}.get(m, ['contour', 'raster'])
        miss = [k for k in need if not g[k]]
        if miss: messagebox.showerror('Не хватает данных', 'Заполните: ' + ', '.join({'shp': 'шейп для проверки', 'raster': 'растр', 'contour': 'контур', 'out': 'папка результата', 'lines': 'линии', 'prev': 'папка прежнего результата', 'data': 'папка с парами растр+шейп'}[k] for k in miss)); return
        for k in need:
            if k != 'out' and not os.path.exists(g[k]): messagebox.showerror('Нет файла', g[k]); return
        os.makedirs(g['out'], exist_ok=True); cmd = build_cmd(m, g['raster'], g['contour'], g['out'], g['lines'], g['prev'], g['kolhoz'], g['mo'], self.keep.get(), self.load.get(), self.dev.get(), g['shp'], g['data'], int(g['epochs'] or 12), g['init'])
        self.log.delete('1.0', 'end'); self.log.insert('end', 'Результат будет сохранён сюда:\n  ' + g['out'] + '\n\n'); self.btn.configure(state='disabled'); self.st.configure(text='Идёт расчёт…'); self.pb['value'] = 0; self.pl.configure(text='Запуск (загрузка модели и растра, первые минуты без цифр — это нормально)…')
        threading.Thread(target=self.run, args=(cmd,), daemon=True).start()

    def run(self, cmd):
        try:
            env = dict(os.environ, SHAPE_RESTORE_SHX='YES', PYTHONIOENCODING='utf-8')
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', env=env, cwd=HERE)
            for line in self.proc.stdout: self.q.put(('log', line))
            rc = self.proc.wait(); self.q.put(('done', rc))
        except Exception as e: self.q.put(('log', 'Ошибка запуска: %s\n' % e)); self.q.put(('done', 1))

    def poll(self):
        try:
            while True:
                t, x = self.q.get_nowait()
                if t == 'log':
                    if 'Warn' in x or 'warn' in x: continue
                    if x.startswith('PROGRESS'):
                        try:
                            _, d, n, el, eta = x.split(); d, n, el, eta = int(d), int(n), int(el), int(eta); self.pb['value'] = 100.0 * d / max(n, 1)
                            self.pl.configure(text='Сеть: %d%%   прошло %d мин %d с, осталось ≈ %d мин' % (100 * d // max(n, 1), el // 60, el % 60, eta // 60 + (1 if eta % 60 else 0)))
                        except ValueError: pass
                        continue
                    if x.startswith('ЭТАП'):
                        self.pl.configure(text=x.strip())
                        if self.v['mode'].get() == 'qa':
                            try: i, n = x.split()[1].split('/'); self.pb['value'] = 100.0 * (int(i) - 1) / int(n)
                            except ValueError: pass
                        elif 'ЭТАП 2' in x: self.pb['value'] = 100
                    self.log.insert('end', x); self.log.see('end')
                else:
                    self.btn.configure(state='normal'); ok = x == 0; self.pb['value'] = 100 if ok else self.pb['value']; self.st.configure(text='Готово' if ok else 'Ошибка (см. журнал)')
                    if ok: self.log.insert('end', '\nГОТОВО. Файлы лежат в папке результата (кнопка «Открыть папку результата»).\n'); messagebox.showinfo('Готово', 'Расчёт закончен.\nРезультат: ' + self.v['out'].get())
        except queue.Empty: pass
        self.after(150, self.poll)

if __name__ == '__main__':
    App().mainloop()

"""Small Tk helpers shared by configuration controls."""

import tkinter as tk
from tkinter import ttk


class Tooltip:
    def __init__(self, widget, text):
        self.widget, self.text = widget, text
        self.window = self.timer = None
        widget._neocr_tooltip = self
        for event in ('<Enter>', '<FocusIn>'):
            widget.bind(event, self.schedule, add='+')
        for event in ('<Leave>', '<FocusOut>', '<ButtonPress>', '<Destroy>'):
            widget.bind(event, self.hide, add='+')

    def schedule(self, event=None):
        self.hide()
        self.timer = self.widget.after(450, self.show)

    def show(self):
        self.timer = None
        if not self.widget.winfo_exists():
            return
        text = self.text() if callable(self.text) else self.text
        if not text:
            return
        window = self.window = tk.Toplevel(self.widget)
        window.wm_overrideredirect(True)
        ttk.Label(window, text=text, padding=8, wraplength=420, relief='solid').pack()
        window.update_idletasks()
        x = min(self.widget.winfo_rootx() + 12, max(0, window.winfo_screenwidth() - window.winfo_reqwidth()))
        y = min(self.widget.winfo_rooty() + self.widget.winfo_height() + 4,
                max(0, window.winfo_screenheight() - window.winfo_reqheight()))
        window.geometry(f'+{max(0, x)}+{max(0, y)}')

    def hide(self, event=None):
        if self.timer is not None:
            self.widget.after_cancel(self.timer)
            self.timer = None
        if self.window is not None:
            self.window.destroy()
            self.window = None


def tooltip_tree(widget, text):
    """Attach help to a compound setting, including disabled controls."""
    Tooltip(widget, text)
    for child in widget.winfo_children():
        tooltip_tree(child, text)


def scrollable_page(notebook, title):
    page = ttk.Frame(notebook)
    notebook.add(page, text=title)
    canvas = tk.Canvas(page, highlightthickness=0)
    scroll = ttk.Scrollbar(page, orient='vertical', command=canvas.yview)
    canvas.configure(yscrollcommand=scroll.set)
    canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    scroll.pack(side=tk.RIGHT, fill=tk.Y)
    content = ttk.Frame(canvas, padding=10)
    handle = canvas.create_window((0, 0), window=content, anchor='nw')
    content.bind('<Configure>', lambda _: canvas.configure(scrollregion=canvas.bbox('all')))
    canvas.bind('<Configure>', lambda event: canvas.itemconfigure(handle, width=event.width))
    def wheel(event):
        if not canvas.winfo_ismapped() or event.widget.winfo_class() in ('TCombobox', 'TSpinbox'):
            return
        direction = -1 if event.num == 4 or event.delta > 0 else 1
        canvas.yview_scroll(direction * max(1, abs(event.delta) // 120), 'units')
        return 'break'

    for event in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
        notebook.winfo_toplevel().bind(event, wheel, add='+')
    Tooltip(scroll, f'Scroll {title.lower()} settings.')
    return content

"""
股票 K 線圖 + 五日均線 + 波量理論分析 + 成交量
互動式版本：可輸入不同股票代號，時間軸跳過非交易日
"""

import time
import json
import os
import sys
import requests
import matplotlib

# 在不同環境選擇可用的互動式 GUI 後端；TkAgg 的安裝並非每個 Linux 都有。
def _select_matplotlib_backend():
    if getattr(sys, "frozen", False):
        return "TkAgg"
    import importlib.util

    candidates = [
        ("tkinter", "TkAgg"),
        ("PyQt6", "QtAgg"),
        ("PyQt5", "QtAgg"),
        ("PySide6", "QtAgg"),
        ("PySide2", "QtAgg"),
        ("gi", "GTK3Agg"),
    ]
    for module_name, backend in candidates:
        if importlib.util.find_spec(module_name) is not None:
            return backend
    raise RuntimeError(
        "找不到可用的圖形介面工具。請安裝 tkinter（Linux 套件 python3-tk）"
        "或 PyQt6；並確認系統可以顯示 GUI。"
    )

matplotlib.use(_select_matplotlib_backend())
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.widgets import Button, TextBox
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

# ── 設定中文字型 ──────────────────────────────────────
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK JP",
    "AR PL UKai CN",
    "Noto Mono",
    "Microsoft JhengHei",
    "Microsoft YaHei",
    "SimHei",
    "Droid Sans Fallback",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


# ═══════════════════════════════════════════════════════
#  資料下載
# ═══════════════════════════════════════════════════════
_tw_stock_name_cache = {}


def _get_tw_stock_name(symbol):
    """從 TWSE/TPEX 取得台股中文名稱，非台股回傳 None"""
    if not symbol.upper().endswith(".TW") and not symbol.upper().endswith(".TWO"):
        return None
    stock_no = symbol.split(".")[0]
    if stock_no in _tw_stock_name_cache:
        return _tw_stock_name_cache[stock_no]
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }
    # 嘗試 TWSE（上市）
    try:
        url = f"https://mis.twse.com.tw/stock/api/getStockInfo.jsp?ex=tse&json=1&delay=0&ex_ch=tse_{stock_no}.tw"
        resp = requests.get(url, headers=headers, timeout=5)
        data = resp.json()
        info_list = data.get("msgArray", [])
        if info_list:
            name = info_list[0].get("n", "")
            if name:
                _tw_stock_name_cache[stock_no] = name
                return name
    except Exception:
        pass
    # 嘗試 TPEX（上櫃）
    try:
        url = f"https://mis.twse.com.tw/stock/api/getStockInfo.jsp?ex=otc&json=1&delay=0&ex_ch=otc_{stock_no}.tw"
        resp = requests.get(url, headers=headers, timeout=5)
        data = resp.json()
        info_list = data.get("msgArray", [])
        if info_list:
            name = info_list[0].get("n", "")
            if name:
                _tw_stock_name_cache[stock_no] = name
                return name
    except Exception:
        pass
    return None


def download_yahoo_finance(symbol, days=90, max_retries=3):
    """直接透過 Yahoo Finance API 下載股票資料"""
    end_ts = int(time.time())
    start_ts = end_ts - days * 86400
    hosts = ["query1.finance.yahoo.com", "query2.finance.yahoo.com"]
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7",
        "Referer": "https://finance.yahoo.com/",
    }
    total_attempts = max_retries * len(hosts)
    for attempt in range(total_attempts):
        host = hosts[attempt % len(hosts)]
        url = (
            f"https://{host}/v8/finance/chart/{symbol}"
            f"?period1={start_ts}&period2={end_ts}&interval=1d"
        )
        try:
            resp = requests.get(url, headers=headers, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            result = data["chart"]["result"][0]
            timestamps = result["timestamp"]
            quote = result["indicators"]["quote"][0]
            meta = result.get("meta", {})
            short_name = meta.get("shortName", symbol)

            # 嘗試取得中文名稱（台股）
            chinese_name = _get_tw_stock_name(symbol)
            if chinese_name:
                short_name = chinese_name

            df = pd.DataFrame({
                "Open":   quote["open"],
                "High":   quote["high"],
                "Low":    quote["low"],
                "Close":  quote["close"],
                "Volume": quote["volume"],
            }, index=pd.to_datetime(timestamps, unit="s", utc=True))
            df.index = df.index.tz_convert("Asia/Taipei").normalize().tz_localize(None)
            df.dropna(subset=["Close"], inplace=True)
            return df, short_name
        except Exception as e:
            print(f"  嘗試 {attempt+1}/{total_attempts} ({host}) 失敗: {e}")
            if attempt < total_attempts - 1:
                time.sleep(1)
    return pd.DataFrame(), symbol


def _yahoo_symbol_exists(symbol, headers, end_ts, start_ts):
    """對兩個 Yahoo Finance 節點查詢，回傳 (成功, 錯誤訊息)"""
    hosts = ["query1.finance.yahoo.com", "query2.finance.yahoo.com"]
    last_err = "網路錯誤"
    for host in hosts:
        url = (
            f"https://{host}/v8/finance/chart/{symbol}"
            f"?period1={start_ts}&period2={end_ts}&interval=1d"
        )
        try:
            resp = requests.get(url, headers=headers, timeout=10)
            data = resp.json()
            chart = data.get("chart", {})
            error = chart.get("error")
            if error:
                last_err = error.get("description", "無效的股票代號")
                continue
            result = chart.get("result")
            if not result or not result[0].get("timestamp"):
                last_err = "查無此股票代號的交易資料"
                continue
            return True, ""
        except Exception as e:
            last_err = f"網路錯誤: {e}"
    return False, last_err


def resolve_yahoo_symbol(symbol):
    """解析正確的 Yahoo Finance 代號：.TW 找不到時自動改試 .TWO，回傳 (最終代號, 錯誤訊息)"""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7",
        "Referer": "https://finance.yahoo.com/",
    }
    end_ts = int(time.time())
    start_ts = end_ts - 30 * 86400

    ok, err = _yahoo_symbol_exists(symbol, headers, end_ts, start_ts)
    if ok:
        return symbol, ""

    # .TW 失敗時自動嘗試 .TWO（台灣上櫃股）
    if symbol.upper().endswith(".TW"):
        alt = symbol[:-3] + ".TWO"
        ok2, err2 = _yahoo_symbol_exists(alt, headers, end_ts, start_ts)
        if ok2:
            return alt, ""

    return symbol, err


def validate_symbol(symbol):
    """先用輕量 API 檢查股票代號是否有效，回傳 (是否有效, 錯誤訊息)"""
    hosts = ["query1.finance.yahoo.com", "query2.finance.yahoo.com"]
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7",
        "Referer": "https://finance.yahoo.com/",
    }
    # 用 period1/period2 方式查詢（與下載函式一致），避免 range=5d 對部分股票誤判
    end_ts = int(time.time())
    start_ts = end_ts - 30 * 86400  # 最近 30 天
    last_err = "網路錯誤"
    for host in hosts:
        url = (
            f"https://{host}/v8/finance/chart/{symbol}"
            f"?period1={start_ts}&period2={end_ts}&interval=1d"
        )
        try:
            resp = requests.get(url, headers=headers, timeout=10)
            data = resp.json()
            chart = data.get("chart", {})
            error = chart.get("error")
            if error:
                last_err = error.get("description", "無效的股票代號")
                continue
            result = chart.get("result")
            if not result or not result[0].get("timestamp"):
                last_err = "查無此股票代號的交易資料"
                continue
            return True, ""
        except Exception as e:
            last_err = f"網路錯誤: {e}"
    return False, last_err


# 歷史紀錄檔案路徑（與腳本/執行檔同目錄；打包成 exe 後也能正確讀寫）
_BASE_DIR = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
HISTORY_FILE = os.path.join(_BASE_DIR, "stock_history.json")


def load_history():
    """從檔案讀取歷史查詢紀錄"""
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            pass
    return []


def save_history(history):
    """將歷史查詢紀錄寫入檔案"""
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
    except IOError:
        pass


# ═══════════════════════════════════════════════════════
#  KD 隨機指標計算
# ═══════════════════════════════════════════════════════
def calc_kd(df, n=9, k_smooth=3, d_smooth=3):
    """
    計算 KD 隨機指標 (Stochastic Oscillator)
    n: RSV 計算週期（預設 9）
    k_smooth / d_smooth: K、D 平滑係數
    回傳 DataFrame 含 RSV, K, D 欄位
    """
    low_min = df["Low"].rolling(window=n, min_periods=1).min()
    high_max = df["High"].rolling(window=n, min_periods=1).max()
    rsv = (df["Close"] - low_min) / (high_max - low_min) * 100
    rsv = rsv.fillna(50)

    k_vals = [50.0]  # 初始值
    d_vals = [50.0]
    for i in range(1, len(rsv)):
        k = k_vals[-1] * 2 / 3 + rsv.iloc[i] / 3
        d = d_vals[-1] * 2 / 3 + k / 3
        k_vals.append(k)
        d_vals.append(d)

    result = df[["Close"]].copy()
    result["RSV"] = rsv.values
    result["K"] = k_vals
    result["D"] = d_vals
    return result


# ═══════════════════════════════════════════════════════
#  波量理論計算
# ═══════════════════════════════════════════════════════
def find_wave_points(close_series, ma_series):
    """
    連續收盤價在五日均線之上 → 找該段最高收盤價 (Close)
    連續收盤價在五日均線之下 → 找該段最低收盤價 (Close)
    高點連低點，低點連高點，形成波量理論線
    回傳 list of (iloc_position, price, 'high'/'low')
    """
    points = []
    mask = ma_series.notna()
    valid_close = close_series[mask].reset_index(drop=True)
    valid_ma = ma_series[mask].reset_index(drop=True)
    valid_iloc = np.where(mask)[0]

    if len(valid_close) == 0:
        return points

    above = valid_close > valid_ma

    segments = []
    current_above = above.iloc[0]
    seg_start = 0
    for i in range(1, len(above)):
        if above.iloc[i] != current_above:
            segments.append((seg_start, i - 1, current_above))
            seg_start = i
            current_above = above.iloc[i]
    segments.append((seg_start, len(above) - 1, current_above))

    for s, e, is_above in segments:
        seg = valid_close.iloc[s:e + 1]
        if is_above:
            local_idx = seg.idxmax()
            points.append((valid_iloc[local_idx], seg.loc[local_idx], "high"))
        else:
            local_idx = seg.idxmin()
            points.append((valid_iloc[local_idx], seg.loc[local_idx], "low"))
    return points


# ═══════════════════════════════════════════════════════
#  繪圖邏輯
# ═══════════════════════════════════════════════════════
class StockChart:
    MAX_HISTORY = 20  # 最多顯示幾筆歷史

    @staticmethod
    def _format_axis_value(axis_name, value):
        if axis_name == "volume":
            if value >= 1e8:
                return f"{value / 1e8:.1f}億"
            if value >= 1e4:
                return f"{value / 1e4:.0f}萬"
            return f"{value:.0f}"
        if axis_name == "bias":
            return f"{value:.2f}%"
        return f"{value:.2f}"

    def __init__(self, symbol="2330.TW"):
        self.symbol = symbol
        self.history = load_history()  # 從檔案載入歷史
        self.hist_buttons = []  # Button 物件
        self.hist_axes = []     # Button 對應的 axes

        self.fig = plt.figure(figsize=(20, 10))
        self.fig.patch.set_facecolor("#1e1e1e")

        # 圖表區域（左側 82%）
        self.ax_price = self.fig.add_axes([0.05, 0.52, 0.74, 0.39])
        self.ax_kd   = self.fig.add_axes([0.05, 0.38, 0.74, 0.12], sharex=self.ax_price)
        self.ax_obv  = self.fig.add_axes([0.05, 0.24, 0.74, 0.12], sharex=self.ax_price)
        self.ax_vol  = self.fig.add_axes([0.05, 0.08, 0.74, 0.14], sharex=self.ax_price)

        # 右側歷史查詢標題
        self.fig.text(0.82, 0.90, "最近查詢", color="#aaa", fontsize=11,
                      ha="left", va="top", fontweight="bold")

        # ── 輸入框 & 按鈕 ─────────────────────
        ax_textbox = self.fig.add_axes([0.58, 0.93, 0.12, 0.04])
        ax_btn = self.fig.add_axes([0.71, 0.93, 0.07, 0.04])

        self.textbox = TextBox(ax_textbox, "股票代號 ", initial=symbol,
                               color="#2e2e2e", hovercolor="#3e3e3e")
        self.textbox.label.set_color("white")
        self.textbox.text_disp.set_color("white")

        self.btn = Button(ax_btn, "查詢", color="#42a5f5", hovercolor="#1e88e5")
        self.btn.label.set_color("white")
        self.btn.label.set_fontweight("bold")
        self.btn.on_clicked(self._on_query)
        self._loading = False  # 資料載入中旗標

        # 也支援 Enter 鍵觸發
        self.textbox.on_submit(self._on_submit)

        # 載入歷史按鈕（從檔案讀取的紀錄）
        self._refresh_history_buttons()

        # ── 滑鼠垂直標線 ───────────────────────────────
        self._crosshair_backgrounds = None
        self._date_labels_cache = []
        self._n_cache = 0
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)
        self.fig.canvas.mpl_connect("draw_event", self._on_draw)

        self.load_and_draw(symbol)

    # ── 事件回呼 ──────────────────────────────────────
    @staticmethod
    def _normalize_symbol(raw):
        """純數字自動補 .TW（預設台股）"""
        s = raw.strip().upper()
        if s and s.isdigit():
            s += ".TW"
        return s

    def _on_query(self, event):
        if self._loading:
            return
        new_symbol = self._normalize_symbol(self.textbox.text)
        if new_symbol:
            self.load_and_draw(new_symbol)

    def _on_submit(self, text):
        if self._loading:
            return
        new_symbol = self._normalize_symbol(text)
        if new_symbol:
            self.load_and_draw(new_symbol)

    def _on_draw(self, event):
        """draw 事件後快取背景供 blitting 用"""
        self._crosshair_backgrounds = [
            self.fig.canvas.copy_from_bbox(a.bbox)
            for a in [self.ax_price, self.ax_kd, self.ax_obv, self.ax_vol]
        ]

    def _on_mouse_move(self, event):
        if self._crosshair_backgrounds is None:
            return
        axes = [self.ax_price, self.ax_kd, self.ax_obv, self.ax_vol]
        axis_meta = {
            self.ax_price: ("price", "#1a3a5c", "#42a5f5"),
            self.ax_kd: ("kd", "#3d2c00", "#ffd600"),
            self.ax_obv: ("bias", "#3b2345", "#ce93d8"),
            self.ax_vol: ("volume", "#163325", "#69f0ae"),
        }
        # 先還原背景
        for bg, a in zip(self._crosshair_backgrounds, axes):
            self.fig.canvas.restore_region(bg)

        if event.inaxes in axes and event.xdata is not None:
            xval = round(event.xdata)
            if 0 <= xval < self._n_cache:
                for a in axes:
                    vl = a.axvline(x=xval, color="#ffffff", linewidth=0.6,
                                   linestyle="--", alpha=0.5, animated=True)
                    a.draw_artist(vl)
                    vl.remove()
                # 在成交量圖下方顯示日期
                date_str = self._date_labels_cache[int(xval)]
                disp = self.ax_vol.transData.transform((xval, 0))
                fig_coord = self.fig.transFigure.inverted().transform(disp)
                txt = self.fig.text(fig_coord[0], 0.06, date_str, color="white",
                                    fontsize=9, ha="center", va="top", animated=True,
                                    bbox=dict(facecolor="#333", alpha=0.8,
                                              edgecolor="#555", pad=2))
                self.fig.draw_artist(txt)
                txt.remove()

        # 在滑鼠所在子圖顯示水平線 + 右側 Y 軸數值
        if event.inaxes in axis_meta and event.ydata is not None:
            axis_name, face_color, edge_color = axis_meta[event.inaxes]
            hl = event.inaxes.axhline(y=event.ydata, color="#ffffff", linewidth=0.6,
                                      linestyle="--", alpha=0.5, animated=True)
            event.inaxes.draw_artist(hl)
            hl.remove()
            price_lbl = event.inaxes.annotate(
                self._format_axis_value(axis_name, event.ydata),
                xy=(0.995, event.ydata), xycoords=("axes fraction", "data"),
                xytext=(0, 10), textcoords="offset points",
                color="white", fontsize=9, va="bottom", ha="right",
                animated=True,
                bbox=dict(facecolor=face_color, alpha=0.92, edgecolor=edge_color, pad=2),
                annotation_clip=True,
            )
            event.inaxes.draw_artist(price_lbl)
            price_lbl.remove()

        for a in axes:
            self.fig.canvas.blit(a.bbox)

    # ── 載入資料 + 重新繪圖 ───────────────────────────
    def _set_loading(self, loading):
        self._loading = loading
        self.btn.label.set_text("載入中..." if loading else "查詢")
        self.btn.color = "#42a5f5" if not loading else "#666"
        self.btn.hovercolor = "#1e88e5" if not loading else "#666"
        self.btn.ax.set_facecolor(self.btn.color)

    def load_and_draw(self, symbol):
        self._set_loading(True)
        # 顯示載入中提示
        self.ax_price.cla()
        self.ax_kd.cla()
        self.ax_obv.cla()
        self.ax_vol.cla()
        for a in [self.ax_price, self.ax_kd, self.ax_obv, self.ax_vol]:
            a.set_facecolor("#1e1e1e")
            a.set_xticks([])
            a.set_yticks([])
        self.ax_price.set_title(
            f"⏳ 正在載入 {symbol} ...",
            color="#ffd600", fontsize=14, pad=15
        )
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        try:
            self._load_and_draw_impl(symbol)
        finally:
            self._set_loading(False)
            # 按鈕狀態隨下一次 draw_idle 一起更新，不額外觸發重繪

    def _load_and_draw_impl(self, symbol):
        # 自動解析正確代號（.TW→.TWO fallback）
        print(f"\n正在驗證 {symbol} ...")
        resolved, err_msg = resolve_yahoo_symbol(symbol)
        if resolved != symbol:
            print(f"  自動修正為 {resolved}（上櫃股）")
            symbol = resolved
        self.symbol = symbol

        valid = not err_msg
        if not valid:
            print(f"股票代號錯誤: {err_msg}")
            self.ax_price.cla()
            self.ax_kd.cla()
            self.ax_obv.cla()
            self.ax_vol.cla()
            for a in [self.ax_price, self.ax_kd, self.ax_obv, self.ax_vol]:
                a.set_facecolor("#1e1e1e")
            self.ax_price.set_title(
                f"❌ 股票代號 [{symbol}] 無效\n{err_msg}",
                color="#ff5252", fontsize=14, pad=15
            )
            for a in [self.ax_price, self.ax_kd, self.ax_obv, self.ax_vol]:
                a.set_xticks([])
                a.set_yticks([])
            self.fig.canvas.draw_idle()
            return

        print(f"正在下載 {symbol} 的股票資料...")
        df, short_name = download_yahoo_finance(symbol, days=150)

        if df.empty:
            print("無法取得股票資料，請確認代碼是否正確。")
            self.ax_price.set_title(f"找不到 {symbol} 的資料", color="red", fontsize=14)
            self.fig.canvas.draw_idle()
            return

        df = df.copy()
        df.index = pd.to_datetime(df.index)
        df["MA5"] = df["Close"].rolling(window=5).mean()
        df["MA20"] = df["Close"].rolling(window=20).mean()
        kd = calc_kd(df)
        df["K"] = kd["K"].values
        df["D"] = kd["D"].values
        print(f"共取得 {len(df)} 筆交易日資料")

        self._add_history(symbol, short_name)
        self._draw(df, symbol, short_name)

    def _draw(self, df, symbol, short_name):
        ax = self.ax_price
        ax_kd = self.ax_kd
        ax_obv = self.ax_obv
        ax_vol = self.ax_vol
        ax.cla()
        ax_kd.cla()
        ax_obv.cla()
        ax_vol.cla()

        for a in [ax, ax_kd, ax_obv, ax_vol]:
            a.set_facecolor("#1e1e1e")

        n = len(df)
        x = np.arange(n)  # 用序號作 x 軸，跳過非交易日
        date_labels = df.index.strftime("%m/%d").tolist()
        self._date_labels_cache = date_labels
        self._n_cache = n

        opens = df["Open"].values
        highs = df["High"].values
        lows = df["Low"].values
        closes = df["Close"].values
        volumes = df["Volume"].values.astype(float)
        ma5 = df["MA5"].values
        ma20 = df["MA20"].values

        bar_w = 0.6

        # ── K 線 ─────────────────────────────────────
        for i in range(n):
            o, h, l, c = opens[i], highs[i], lows[i], closes[i]
            if o > c:
                color = "#00c853"  # 綠 K（跌）
                body_bottom, body_height = c, o - c
            else:
                color = "#ff1744"  # 紅 K（漲）
                body_bottom, body_height = o, c - o

            ax.plot([x[i], x[i]], [l, h], color=color, linewidth=0.8)
            if body_height == 0:
                body_height = (h - l) * 0.01 or 0.1
            ax.add_patch(Rectangle(
                (x[i] - bar_w / 2, body_bottom), bar_w, body_height,
                facecolor=color, edgecolor=color, linewidth=0.5
            ))

        # ── 五日均線 ─────────────────────────────────
        ax.plot(x, ma5, color="#ffd600", linewidth=1.5, zorder=5)

        # ── 二十日均線 ───────────────────────────────
        ax.plot(x, ma20, color="#ff6d00", linewidth=1.5, zorder=5)

        # ── 股價 y 軸範圍 ────────────────────────────
        price_min = np.nanmin(lows)
        price_max = np.nanmax(highs)
        price_margin = (price_max - price_min) * 0.08
        ax.set_ylim(price_min - price_margin, price_max + price_margin)

        # ── 波量理論 ─────────────────────────────────
        wave_points = find_wave_points(
            pd.Series(closes), pd.Series(ma5)
        )
        if wave_points:
            wp_x = [p[0] for p in wave_points]
            wp_y = [p[1] for p in wave_points]
            wp_t = [p[2] for p in wave_points]

            ax.plot(wp_x, wp_y, color="#42a5f5", linewidth=2,
                    linestyle="--", zorder=6)

            for wx, wy, wt in zip(wp_x, wp_y, wp_t):
                if wt == "high":
                    ax.plot(wx, wy, marker="v", color="#ff1744",
                            markersize=10, zorder=7)
                    ax.annotate(f"H:{wy:.1f}", (wx, wy),
                                textcoords="offset points", xytext=(0, 12),
                                fontsize=8, color="#ff1744", ha="center",
                                fontweight="bold", annotation_clip=False)
                else:
                    ax.plot(wx, wy, marker="^", color="#00c853",
                            markersize=10, zorder=7)
                    ax.annotate(f"L:{wy:.1f}", (wx, wy),
                                textcoords="offset points", xytext=(0, -16),
                                fontsize=8, color="#00c853", ha="center",
                                fontweight="bold", annotation_clip=False)

        # ── KD 隨機指標 ─────────────────────────────
        k_vals = df["K"].values
        d_vals = df["D"].values
        ax_kd.plot(x, k_vals, color="#ffd600", linewidth=1.2, label="K")
        ax_kd.plot(x, d_vals, color="#42a5f5", linewidth=1.2, label="D")
        ax_kd.axhline(y=80, color="#ff5252", linewidth=0.8, linestyle="--", alpha=0.6)
        ax_kd.axhline(y=20, color="#69f0ae", linewidth=0.8, linestyle="--", alpha=0.6)

        # ── KD 交叉標記 ─────────────────────────────
        for i in range(1, n):
            prev_diff = k_vals[i - 1] - d_vals[i - 1]
            curr_diff = k_vals[i] - d_vals[i]
            if prev_diff <= 0 < curr_diff:
                # 黃金交叉（K 上穿 D）
                cross_val = k_vals[i]
                ax_kd.plot(x[i], cross_val, marker="^", color="#ff1744",
                           markersize=8, zorder=7)
                ax_kd.annotate(f"{cross_val:.1f}", (x[i], cross_val),
                               textcoords="offset points", xytext=(0, 8),
                               fontsize=7, color="#ff1744", ha="center",
                               fontweight="bold")
            elif prev_diff >= 0 > curr_diff:
                # 死亡交叉（K 下穿 D）
                cross_val = k_vals[i]
                ax_kd.plot(x[i], cross_val, marker="v", color="#69f0ae",
                           markersize=8, zorder=7)
                ax_kd.annotate(f"{cross_val:.1f}", (x[i], cross_val),
                               textcoords="offset points", xytext=(0, -12),
                               fontsize=7, color="#69f0ae", ha="center",
                               fontweight="bold")

        ax_kd.set_ylim(-5, 105)
        ax_kd.set_ylabel("KD", fontsize=10, color="white")
        ax_kd.legend(loc="upper left", fontsize=8,
                     facecolor="#2e2e2e", edgecolor="#555", labelcolor="white")

        # ── 乖離率（MA5） ─────────────────────────────
        bias = np.full(n, np.nan, dtype=float)
        for i in range(n):
            if pd.notna(ma5[i]) and abs(ma5[i]) > 1e-12:
                bias[i] = (closes[i] - ma5[i]) / ma5[i] * 100
        bias = np.nan_to_num(bias, nan=0.0)
        ax_obv.plot(x, bias, color="#ce93d8", linewidth=1.2)
        ax_obv.axhline(y=0, color="#666", linewidth=0.5)
        ax_obv.set_ylabel("乖離率(%)", fontsize=10, color="white")
        valid_bias = bias[np.isfinite(bias)]
        if len(valid_bias) > 0:
            max_abs = float(np.max(np.abs(valid_bias)))
            if max_abs > 0:
                ax_obv.set_ylim(-max_abs * 1.15, max_abs * 1.15)
            else:
                ax_obv.set_ylim(-10, 10)
        else:
            ax_obv.set_ylim(-10, 10)
        # 乖離率 y 軸格式化
        def bias_fmt(val, _):
            return f"{val:.1f}%"
        ax_obv.yaxis.set_major_formatter(FuncFormatter(bias_fmt))

        # ── 成交量直條圖 ─────────────────────────────
        vol_colors = ["#ff1744" if closes[i] >= opens[i] else "#00c853"
                       for i in range(n)]
        ax_vol.bar(x, volumes, width=bar_w, color=vol_colors, alpha=0.85)

        # 成交量 y 軸格式化（萬 / 億）
        def vol_fmt(val, _):
            if val >= 1e8:
                return f"{val/1e8:.1f}億"
            elif val >= 1e4:
                return f"{val/1e4:.0f}萬"
            return f"{val:.0f}"
        ax_vol.yaxis.set_major_formatter(FuncFormatter(vol_fmt))

        # ── x 軸：只顯示交易日日期 ───────────────────
        def date_fmt(val, _):
            idx = int(round(val))
            if 0 <= idx < n:
                return date_labels[idx]
            return ""

        ax.xaxis.set_major_formatter(FuncFormatter(date_fmt))
        # 每隔約 5 個交易日顯示一個刻度
        tick_step = max(1, n // 12)
        ax.set_xticks(x[::tick_step])
        ax.set_xlim(-0.8, n - 0.2)

        # ── 圖表美化 ─────────────────────────────────
        for a in [ax, ax_kd, ax_obv, ax_vol]:
            a.tick_params(axis="both", colors="white", labelsize=9)
            a.tick_params(axis="y", right=True, labelright=True)
            for spine in a.spines.values():
                spine.set_color("#444")
            a.grid(True, alpha=0.15, color="white")

        plt.setp(ax.get_xticklabels(), visible=False)  # K 線圖隱藏 x label
        plt.setp(ax_kd.get_xticklabels(), visible=False)  # KD 圖隱藏 x label
        plt.setp(ax_obv.get_xticklabels(), visible=False)  # 乖離率圖隱藏 x label
        ax_vol.tick_params(axis="x", rotation=45)

        ax_vol.set_ylabel("成交量", fontsize=10, color="white")
        ax.set_ylabel("價格", fontsize=11, color="white")

        # ── 圖例 ─────────────────────────────────────
        legend_elements = [
            Line2D([0], [0], color="#ff1744", lw=8, label="紅K（收盤≥開盤）"),
            Line2D([0], [0], color="#00c853", lw=8, label="綠K（開盤>收盤）"),
            Line2D([0], [0], color="#ffd600", lw=1.5, label="MA5"),
            Line2D([0], [0], color="#ff6d00", lw=1.5, label="MA20"),
            Line2D([0], [0], color="#42a5f5", lw=2, linestyle="--", label="波量理論線"),
            Line2D([0], [0], marker="v", color="#ff1744", lw=0, markersize=8, label="波段高點"),
            Line2D([0], [0], marker="^", color="#00c853", lw=0, markersize=8, label="波段低點"),
        ]
        ax.legend(handles=legend_elements, loc="upper left", fontsize=9,
                  facecolor="#2e2e2e", edgecolor="#555", labelcolor="white")

        start_str = df.index[0].strftime("%Y-%m-%d")
        end_str = df.index[-1].strftime("%Y-%m-%d")
        ax.set_title(
            f"{short_name} ({symbol})  K 線 + MA5 + 波量理論 + KD + 成交量\n"
            f"{start_str} ~ {end_str}",
            fontsize=14, color="white", pad=12
        )

        self.fig.canvas.draw_idle()

    # ── 歷史查詢面板 ───────────────────────
    def _add_history(self, symbol, short_name):
        """\u5c07\u67e5\u8a62\u7d00\u9304\u52a0\u5165\u6b77\u53f2\uff0c\u6700\u65b0\u5728\u524d\uff0c\u4e0d\u91cd\u8907"""
        entry = (symbol, short_name)
        # 移除舊的相同項目
        self.history = [h for h in self.history if h[0] != symbol]
        self.history.insert(0, entry)
        self.history = self.history[:self.MAX_HISTORY]
        save_history(self.history)  # 存檔
        self._refresh_history_buttons()

    def _refresh_history_buttons(self):
        """\u91cd\u65b0\u7e6a\u88fd\u53f3\u5074\u6b77\u53f2\u6309\u9215"""
        # 清除舊的 axes
        for a in self.hist_axes:
            a.remove()
        self.hist_axes.clear()
        self.hist_buttons.clear()

        for i, (sym, name) in enumerate(self.history):
            y_pos = 0.86 - i * 0.045
            ax_h = self.fig.add_axes([0.82, y_pos, 0.16, 0.035])
            display = f"{sym}  {name}" if name != sym else sym
            # 截斷過長名稱
            if len(display) > 18:
                display = display[:17] + "…"
            btn_h = Button(ax_h, display, color="#2e2e2e", hovercolor="#42a5f5")
            btn_h.label.set_color("white")
            btn_h.label.set_fontsize(9)
            # 用 lambda 陷阱處理
            btn_h.on_clicked(lambda _, s=sym: self._on_history_click(s))
            self.hist_axes.append(ax_h)
            self.hist_buttons.append(btn_h)

        self.fig.canvas.draw_idle()

    def _on_history_click(self, symbol):
        if self._loading:
            return
        self.textbox.set_val(symbol)
        self.load_and_draw(symbol)


# ═══════════════════════════════════════════════════════
#  啟動
# ═══════════════════════════════════════════════════════
hist = load_history()
initial_symbol = hist[0][0] if hist else "2330.TW"
chart = StockChart(initial_symbol)
plt.show()

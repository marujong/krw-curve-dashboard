"""
KRW 국고채 금리커브 모니터 & 스프레드 백테스트
데이터: 한국은행 ECOS Open API (시장금리, 일별)
"""

import re
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(page_title="KRW 금리커브 모니터", page_icon="📈", layout="wide")

# ── 색상 (시리즈 순서 고정) ─────────────────────────────────────────
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
NEUTRAL = "#8a8a8a"

ECOS_BASE = "https://ecos.bok.or.kr/api"
DEFAULT_STAT_CODE = "817Y002"  # 시장금리(일별)


# ── ECOS 데이터 수집 ────────────────────────────────────────────────
class EcosError(Exception):
    pass


def _ecos_call(path: str) -> dict:
    r = requests.get(f"{ECOS_BASE}/{path}", timeout=20)
    r.raise_for_status()
    js = r.json()
    if "RESULT" in js:  # 오류 또는 데이터 없음
        code = js["RESULT"].get("CODE", "")
        msg = js["RESULT"].get("MESSAGE", "")
        raise EcosError(f"{code} {msg}")
    return js


def _ktb_items(key: str, stat_code: str) -> pd.DataFrame:
    js = _ecos_call(f"StatisticItemList/{key}/json/kr/1/1000/{stat_code}")
    rows = pd.DataFrame(js["StatisticItemList"]["row"])
    rows = rows[rows["CYCLE"] == "D"]
    out = []
    for _, r in rows.iterrows():
        m = re.fullmatch(r"국고채\s*\((\d+)년\)", str(r["ITEM_NAME"]).strip())
        if m:
            out.append({"code": r["ITEM_CODE"], "years": int(m.group(1))})
    return pd.DataFrame(out).drop_duplicates("years").sort_values("years")


def _find_stat_code(key: str) -> str:
    """기본 통계표 코드가 바뀌었을 때 '시장금리(일별)' 표를 자동으로 찾는다."""
    js = _ecos_call(f"StatisticTableList/{key}/json/kr/1/10000")
    for r in js["StatisticTableList"]["row"]:
        name = str(r.get("STAT_NAME", ""))
        if "시장금리" in name and "일" in name and r.get("CYCLE") == "D":
            return r["STAT_CODE"]
    raise EcosError("시장금리(일별) 통계표를 찾지 못했습니다.")


@st.cache_data(ttl=6 * 3600, show_spinner="한국은행 ECOS에서 국고채 금리를 불러오는 중...")
def load_ecos(key: str, start: str, end: str) -> pd.DataFrame:
    stat_code = DEFAULT_STAT_CODE
    try:
        items = _ktb_items(key, stat_code)
        if items.empty:
            raise EcosError("국고채 항목 없음")
    except EcosError:
        stat_code = _find_stat_code(key)
        items = _ktb_items(key, stat_code)

    series = {}
    for _, it in items.iterrows():
        rows, page, size = [], 1, 10000
        while True:
            a, b = (page - 1) * size + 1, page * size
            try:
                js = _ecos_call(
                    f"StatisticSearch/{key}/json/kr/{a}/{b}/{stat_code}/D/{start}/{end}/{it['code']}"
                )
            except EcosError:
                break
            block = js["StatisticSearch"]
            rows += block["row"]
            if b >= int(block["list_total_count"]):
                break
            page += 1
        if rows:
            s = pd.Series(
                pd.to_numeric([r["DATA_VALUE"] for r in rows], errors="coerce"),
                index=pd.to_datetime([r["TIME"] for r in rows], format="%Y%m%d"),
            )
            series[f"{it['years']}Y"] = s
    if not series:
        raise EcosError("받아온 데이터가 없습니다.")
    df = pd.DataFrame(series).sort_index()
    return df.dropna(how="all")


def demo_data(start: date, end: date) -> pd.DataFrame:
    """API 키가 없을 때 화면 확인용 모의 데이터 (실제 시장 데이터 아님)."""
    rng = np.random.default_rng(7)
    idx = pd.bdate_range(start, end)
    n = len(idx)
    level, slope = np.full(n, 3.0), np.full(n, 0.35)
    for t in range(1, n):  # 레벨·기울기 모두 평균회귀
        level[t] = level[t - 1] + 0.004 * (3.0 - level[t - 1]) + rng.normal(0, 0.03)
        slope[t] = slope[t - 1] + 0.03 * (0.35 - slope[t - 1]) + rng.normal(0, 0.025)
    tenors = [1, 2, 3, 5, 10, 20, 30]
    cols = {}
    for y in tenors:
        w = np.log1p(y) / np.log1p(30)
        cols[f"{y}Y"] = np.round(level + slope * w + rng.normal(0, 0.008, n), 3)
    return pd.DataFrame(cols, index=idx)


# ── 공통 유틸 ───────────────────────────────────────────────────────
def years_of(col: str) -> int:
    return int(col.rstrip("Y"))


def asof(df: pd.DataFrame, d) -> pd.Timestamp:
    """d 이전(포함) 가장 가까운 영업일."""
    d = pd.Timestamp(d)
    pos = df.index.searchsorted(d, side="right") - 1
    return df.index[max(pos, 0)]


def style(fig: go.Figure, ytitle: str, height: int = 420) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        yaxis_title=ytitle,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)", zeroline=False)
    return fig


# ── 사이드바 ────────────────────────────────────────────────────────
st.sidebar.title("⚙️ 설정")
years_back = st.sidebar.slider("조회 기간 (년)", 1, 10, 5)
end_d = date.today()
start_d = end_d - timedelta(days=365 * years_back)

try:
    API_KEY = st.secrets.get("ECOS_API_KEY", "")
except Exception:
    API_KEY = ""

demo = False
if API_KEY:
    try:
        df = load_ecos(API_KEY, start_d.strftime("%Y%m%d"), end_d.strftime("%Y%m%d"))
    except Exception as e:
        st.sidebar.error(f"ECOS 호출 실패: {e}")
        df, demo = demo_data(start_d, end_d), True
else:
    df, demo = demo_data(start_d, end_d), True

if demo:
    st.warning("⚠️ 데모 모드: ECOS API 키가 설정되지 않아 **모의 데이터**를 표시합니다. 실제 시장 금리가 아닙니다.")

tenors = sorted(df.columns, key=years_of)
last_day = df.index[-1]

st.title("📈 KRW 국고채 금리커브 모니터")
st.caption(
    f"데이터: 한국은행 ECOS 시장금리(일별) · 최신 기준일 {last_day:%Y-%m-%d} · "
    f"만기 {', '.join(tenors)}"
)

# 상단 지표
def spread_bp(a: str, b: str) -> pd.Series:
    return (df[a] - df[b]) * 100

kpi_cols = [t for t in ["3Y", "10Y", "30Y"] if t in tenors]
cols = st.columns(len(kpi_cols) + 1)
prev_day = df.index[-2] if len(df) > 1 else last_day
for c, t in zip(cols, kpi_cols):
    now, prev = df.at[last_day, t], df.at[prev_day, t]
    c.metric(f"국고채 {t}", f"{now:.3f}%", f"{(now - prev) * 100:+.1f}bp", delta_color="off")
if {"10Y", "3Y"} <= set(tenors):
    s = spread_bp("10Y", "3Y")
    cols[-1].metric("10Y–3Y 스프레드", f"{s.iloc[-1]:.1f}bp", f"{s.iloc[-1] - s.iloc[-2]:+.1f}bp", delta_color="off")

tab1, tab2, tab3, tab4 = st.tabs(["금리커브", "금리·스프레드 추이", "스프레드 백테스트", "소개"])

# ── 탭 1: 금리커브 ──────────────────────────────────────────────────
with tab1:
    c1, c2 = st.columns([1, 2])
    base = c1.date_input("기준일", value=last_day.date(), min_value=df.index[0].date(), max_value=last_day.date())
    compare_opts = {"1주 전": 7, "1개월 전": 30, "3개월 전": 91, "1년 전": 365}
    chosen = c2.multiselect("비교 시점", list(compare_opts), default=["1개월 전", "1년 전"])

    base_ts = asof(df, base)
    curves = [("기준일", base_ts)] + [(k, asof(df, base_ts - timedelta(days=compare_opts[k]))) for k in chosen]

    fig = go.Figure()
    x = [years_of(t) for t in tenors]
    for i, (label, d) in enumerate(curves):
        y = df.loc[d, tenors]
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines+markers", name=f"{label} ({d:%Y-%m-%d})",
            line=dict(color=SERIES[i], width=2), marker=dict(size=8),
            hovertemplate="%{x}년: %{y:.3f}%<extra></extra>",
        ))
    fig.update_xaxes(title="만기 (년)", tickvals=x, ticktext=tenors)
    fig.update_layout(hovermode="closest")
    st.plotly_chart(style(fig, "금리 (%)"), width="stretch")

    tbl = pd.DataFrame({"기준일 금리(%)": df.loc[base_ts, tenors].round(3)})
    for label, d in curves[1:]:
        tbl[f"vs {label} (bp)"] = ((df.loc[base_ts, tenors] - df.loc[d, tenors]) * 100).round(1)
    st.dataframe(tbl.T, width="stretch")

    if len(curves) > 1:
        d0 = curves[-1][1]
        chg = (df.loc[base_ts, tenors] - df.loc[d0, tenors]) * 100
        short, long_ = chg[tenors[0]], chg[tenors[-1]]
        move = "상승" if chg.mean() > 0 else "하락"
        shape = "스티프닝(장단기 차 확대)" if long_ - short > 0 else "플래트닝(장단기 차 축소)"
        st.info(f"**{curves[-1][0]} 대비**: 커브 평균 {chg.mean():+.1f}bp {move}, "
                f"{tenors[0]}–{tenors[-1]} 구간은 {shape} ({long_ - short:+.1f}bp)")

# ── 탭 2: 추이 ──────────────────────────────────────────────────────
with tab2:
    pick = st.multiselect("만기 선택", tenors, default=[t for t in ["3Y", "10Y", "30Y"] if t in tenors])
    fig = go.Figure()
    for t in pick:
        fig.add_trace(go.Scatter(x=df.index, y=df[t], name=f"국고채 {t}",
                                 line=dict(color=SERIES[tenors.index(t) % len(SERIES)], width=2)))
    st.plotly_chart(style(fig, "금리 (%)"), width="stretch")

    pairs = [(a, b) for a, b in [("10Y", "3Y"), ("30Y", "10Y"), ("5Y", "3Y"), ("3Y", "1Y")] if a in tenors and b in tenors]
    sp = st.multiselect("스프레드 선택", [f"{a}–{b}" for a, b in pairs], default=[f"{a}–{b}" for a, b in pairs[:2]])
    fig = go.Figure()
    all_pair_names = [f"{a}–{b}" for a, b in pairs]
    for name in sp:
        i = all_pair_names.index(name)
        a, b = name.split("–")
        fig.add_trace(go.Scatter(x=df.index, y=spread_bp(a, b), name=name, line=dict(color=SERIES[i], width=2)))
    fig.add_hline(y=0, line=dict(color=NEUTRAL, width=1, dash="dot"))
    st.plotly_chart(style(fig, "스프레드 (bp)"), width="stretch")
    st.caption("스프레드가 0 아래면 장기금리가 단기금리보다 낮은 역전 상태입니다.")

# ── 탭 3: 백테스트 ──────────────────────────────────────────────────
def backtest(s: pd.Series, window: int, z_in: float, z_out: float, cost_bp: float):
    """스프레드 z-score 평균회귀 전략.
    pos=+1 스티프너(스프레드 확대 시 이익), pos=-1 플래트너(축소 시 이익).
    t일 종가로 신호를 판단하고 t+1일부터 포지션 손익 반영 (미래 정보 사용 없음).
    """
    s = s.dropna()
    mu = s.rolling(window).mean()
    sd = s.rolling(window).std()
    z = (s - mu) / sd

    pos = np.zeros(len(s))
    state = 0
    for i in range(len(s)):
        zi = z.iloc[i]
        if np.isnan(zi):
            pos[i] = 0
            continue
        if state == 0:
            if zi > z_in:
                state = -1  # 과도하게 벌어짐 → 축소에 베팅
            elif zi < -z_in:
                state = 1   # 과도하게 좁혀짐 → 확대에 베팅
        elif abs(zi) < z_out:
            state = 0
        pos[i] = state
    pos = pd.Series(pos, index=s.index)

    held = pos.shift(1).fillna(0)
    pnl = held * s.diff().fillna(0)
    pnl -= pos.diff().abs().fillna(0) * cost_bp
    eq = pnl.cumsum()

    trades, cur = [], None
    for d, p in pos.items():
        if cur is None and p != 0:
            cur = {"진입일": d, "방향": "스티프너" if p > 0 else "플래트너", "진입 스프레드(bp)": s[d], "_p": p}
        elif cur is not None and p != cur["_p"]:
            cur.update({"청산일": d, "청산 스프레드(bp)": s[d]})
            cur["손익(bp)"] = cur["_p"] * (s[d] - cur["진입 스프레드(bp)"]) - 2 * cost_bp
            trades.append(cur)
            cur = None
            if p != 0:
                cur = {"진입일": d, "방향": "스티프너" if p > 0 else "플래트너", "진입 스프레드(bp)": s[d], "_p": p}
    if cur is not None:
        d = s.index[-1]
        cur.update({"청산일": pd.NaT, "청산 스프레드(bp)": s[d]})
        cur["손익(bp)"] = cur["_p"] * (s[d] - cur["진입 스프레드(bp)"]) - cost_bp
        trades.append(cur)
    tdf = pd.DataFrame(trades).drop(columns="_p", errors="ignore")
    return z, pos, eq, tdf


with tab3:
    st.markdown("**아이디어**: 장단기 스프레드가 최근 평균에서 크게 벗어나면 다시 평균으로 돌아온다고 가정하고 진입합니다.")
    c1, c2, c3, c4, c5 = st.columns(5)
    pair_names = [f"{a}–{b}" for a, b in pairs]
    pair = c1.selectbox("스프레드", pair_names, index=0)
    window = c2.slider("기준 기간 (영업일)", 20, 250, 60, step=10)
    z_in = c3.slider("진입 z", 1.0, 3.0, 1.5, step=0.1)
    z_out = c4.slider("청산 z", 0.0, 1.0, 0.5, step=0.1)
    cost = c5.number_input("거래비용 (bp/회)", 0.0, 5.0, 0.5, step=0.1)

    a, b = pair.split("–")
    s = spread_bp(a, b)
    z, pos, eq, trades = backtest(s, window, z_in, z_out, cost)

    closed = trades.dropna(subset=["청산일"]) if not trades.empty else trades
    dd = eq - eq.cummax()
    m = st.columns(5)
    m[0].metric("누적 손익", f"{eq.iloc[-1]:+.1f}bp")
    m[1].metric("거래 횟수", f"{len(trades)}회")
    m[2].metric("승률 (청산 기준)", f"{(closed['손익(bp)'] > 0).mean() * 100:.0f}%" if len(closed) else "–")
    m[3].metric("최대 낙폭", f"{dd.min():.1f}bp")
    m[4].metric("포지션 보유 비중", f"{(pos != 0).mean() * 100:.0f}%")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=z.index, y=z, name="z-score", line=dict(color=SERIES[0], width=2)))
    for lvl in [z_in, -z_in, z_out, -z_out]:
        fig.add_hline(y=lvl, line=dict(color=NEUTRAL, width=1, dash="dash" if abs(lvl) == z_in else "dot"))
    st.plotly_chart(style(fig, f"{pair} z-score", 300), width="stretch")
    st.caption(f"파선(±{z_in}) 밖으로 나가면 진입, 점선(±{z_out}) 안으로 돌아오면 청산")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=eq.index, y=eq, name="누적 손익", line=dict(color=SERIES[1], width=2),
                             hovertemplate="%{x|%Y-%m-%d}: %{y:.1f}bp<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=NEUTRAL, width=1, dash="dot"))
    st.plotly_chart(style(fig, "누적 손익 (bp)", 300), width="stretch")

    with st.expander(f"거래 내역 ({len(trades)}건)"):
        if trades.empty:
            st.write("진입 조건을 만족한 거래가 없습니다.")
        else:
            show = trades.copy()
            for col in ["진입일", "청산일"]:
                show[col] = pd.to_datetime(show[col]).dt.strftime("%Y-%m-%d").fillna("보유 중")
            st.dataframe(show.round(1), width="stretch", hide_index=True)

    with st.expander("전략 설명과 한계"):
        st.markdown(f"""
- **손익 단위**: 듀레이션 중립(DV01 매칭)으로 {a}·{b}를 반대로 잡았다고 가정한 **스프레드 변화(bp)** 입니다.
  실제 원화 손익은 포지션 규모(DV01)에 따라 달라집니다.
- **신호**: 최근 {window}영업일 평균·표준편차로 z-score 계산 → |z| > {z_in}이면 진입, |z| < {z_out}이면 청산.
- **미래 정보 미사용**: 오늘 종가로 판단한 포지션은 다음 영업일 변동부터 손익에 반영합니다.
- **반영하지 않은 것**: 캐리·롤다운, 레포(RP) 조달비용, 호가 스프레드 외 체결 리스크, 국채선물로 구현할 때의 베이시스.
- 금리 레벨이 구조적으로 바뀌는 국면(예: 금리 인상기)에는 평균회귀 가정이 깨질 수 있습니다.
""")

# ── 탭 4: 소개 ──────────────────────────────────────────────────────
with tab4:
    st.markdown("""
### 만든 이유
채권 운용 데스크가 매일 보는 원화 금리커브를 직접 수집·시각화하고,
간단한 상대가치(RV) 아이디어를 데이터로 검증해 보려고 만들었습니다.

### 구성
- **데이터 수집**: 한국은행 ECOS Open API에서 국고채 만기별 일별 금리를 자동으로 불러옵니다 (6시간 캐시).
- **금리커브**: 기준일과 과거 시점의 커브를 겹쳐 보고 만기별 변화(bp)를 표로 정리합니다.
- **추이**: 만기별 금리와 장단기 스프레드 흐름을 확인합니다.
- **백테스트**: 스프레드 z-score 기반 평균회귀 전략을 파라미터를 바꿔가며 검증합니다.

### 도구
Python · Streamlit · Plotly · pandas · GitHub · AI 코딩 툴(Claude)을 활용한 프로토타이핑
""")

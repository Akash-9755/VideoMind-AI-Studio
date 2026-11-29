import html
import inspect
import os
import re
import tempfile

import streamlit as st

from main import run_pipeline
from core.rag_engine import ask_question
from core.summarize import generate_quiz
from core.vector_store import format_time

import shutil
import subprocess

with st.expander("System Diagnostics"):
    for runtime in ["node", "deno", "ffmpeg"]:
        path = shutil.which(runtime)

        st.write(f"**{runtime}:**", path or "Not installed")

        if path:
            result = subprocess.run(
                [runtime, "--version"],
                capture_output=True,
                text=True
            )
            st.code(result.stdout or result.stderr)
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

st.set_page_config(
    page_title="VideoMind AI",
    page_icon="logo.png",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ====================================================================== STYLE
FONTS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;700;800&family=Inter:wght@400;500;600&display=swap');
</style>"""

CSS = """
<style>
:root{
  --bg:#03060f; --line:rgba(112,134,255,.26); --text:#eaf0ff; --muted:#93a0cf;
  --blue:#4f8cff; --violet:#8b5cf6; --cyan:#38d6ff; --mint:#4ef0c0;
  --display:'Plus Jakarta Sans','Segoe UI',system-ui,sans-serif; --body:'Inter','Segoe UI',system-ui,sans-serif;
}
@property --a{syntax:'<angle>'; initial-value:0deg; inherits:false}

html, body, .stApp, .stMarkdown, input, textarea, button, label{font-family:var(--body)}
.stApp{background:var(--bg); color:var(--text)}
[data-testid="stHeader"]{background:transparent}
#MainMenu, footer{visibility:hidden}
.block-container{position:relative; z-index:2; max-width:1500px; padding:1.3rem 2.2rem 4rem}

/* ---------- background: drifting glow + twinkling stars ---------- */
.stApp::before{content:""; position:fixed; inset:-15%; z-index:0; pointer-events:none;
  background:
    radial-gradient(40% 36% at 80% 10%, rgba(139,92,246,.36), transparent 70%),
    radial-gradient(36% 34% at 10% 80%, rgba(79,140,255,.32), transparent 70%),
    radial-gradient(30% 28% at 50% 48%, rgba(56,214,255,.10), transparent 70%);
  filter:blur(26px); animation:drift 24s ease-in-out infinite alternate}
.stApp::after{content:""; position:fixed; inset:0; z-index:1; pointer-events:none;
  background-image:
    radial-gradient(1.4px 1.4px at 6% 12%, rgba(255,255,255,.9), transparent),
    radial-gradient(1px 1px at 14% 62%, rgba(180,200,255,.8), transparent),
    radial-gradient(1.6px 1.6px at 23% 28%, rgba(255,255,255,.8), transparent),
    radial-gradient(1px 1px at 31% 84%, rgba(255,255,255,.7), transparent),
    radial-gradient(1.4px 1.4px at 42% 9%, rgba(180,200,255,.9), transparent),
    radial-gradient(1px 1px at 51% 71%, rgba(255,255,255,.8), transparent),
    radial-gradient(1.6px 1.6px at 63% 38%, rgba(255,255,255,.8), transparent),
    radial-gradient(1px 1px at 72% 92%, rgba(180,200,255,.8), transparent),
    radial-gradient(1.4px 1.4px at 81% 19%, rgba(255,255,255,.9), transparent),
    radial-gradient(1px 1px at 89% 57%, rgba(255,255,255,.7), transparent),
    radial-gradient(1.6px 1.6px at 95% 80%, rgba(180,200,255,.9), transparent),
    radial-gradient(1px 1px at 37% 47%, rgba(255,255,255,.6), transparent);
  animation:twinkle 5s ease-in-out infinite alternate}
@keyframes drift{0%{transform:translate3d(-2%,-1%,0) scale(1)}100%{transform:translate3d(3%,2%,0) scale(1.08)}}
@keyframes twinkle{0%{opacity:.35}100%{opacity:1}}
@keyframes rise{from{opacity:0; transform:translateY(20px)}to{opacity:1; transform:none}}
@keyframes sheen{0%,100%{background-position:0% 0}50%{background-position:100% 0}}
@keyframes spin{to{--a:360deg}}
@keyframes rot{to{transform:rotate(360deg)}}
@keyframes pop{from{opacity:0; transform:translateY(10px) scale(.97)}to{opacity:1; transform:none}}
@keyframes pulse{0%{transform:scale(.8); opacity:.9}100%{transform:scale(1.7); opacity:0}}
@keyframes floaty{0%,100%{transform:translateY(-5px)}50%{transform:translateY(7px)}}
@keyframes flow{to{background-position:16px 0}}
@keyframes ping{0%,100%{box-shadow:0 0 0 0 rgba(78,240,192,.6)}50%{box-shadow:0 0 0 7px rgba(78,240,192,0)}}
@keyframes glow{0%,100%{box-shadow:0 0 14px rgba(79,140,255,.45)}50%{box-shadow:0 0 28px rgba(139,92,246,.75)}}
@keyframes bounce{0%,80%,100%{transform:translateY(0); opacity:.5}40%{transform:translateY(-5px); opacity:1}}
@keyframes slide{from{margin-left:0}to{margin-left:65%}}

/* ---------- glowing animated border (video card, chat, input panel) ---------- */
.glow, .st-key-analyze, .st-key-vcard, .st-key-chat{
  position:relative; border:1.5px solid transparent; border-radius:24px;
  background:linear-gradient(rgba(7,12,36,.92),rgba(6,10,30,.94)) padding-box,
             conic-gradient(from var(--a), #4f8cff, #8b5cf6, #38d6ff, #4f8cff) border-box;
  box-shadow:0 24px 70px rgba(0,0,0,.55), 0 0 60px rgba(79,140,255,.18);
  animation:spin 9s linear infinite}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"]{background:linear-gradient(180deg,rgba(7,11,32,.97),rgba(4,7,22,.97)); border-right:1px solid var(--line)}
.brand{display:flex; align-items:center; gap:.7rem; font-family:var(--display); font-weight:800; font-size:1.35rem; margin:.2rem 0 1.1rem}
.logo{width:38px; height:38px; border-radius:12px; display:grid; place-items:center; animation:glow 3s ease-in-out infinite;
  background:linear-gradient(135deg,var(--blue),var(--violet))}
.logo svg{width:18px; height:18px; fill:#fff}
.side-h{font-size:.72rem; letter-spacing:.14em; color:var(--muted); margin:1.3rem 0 .4rem .3rem; font-weight:600}
.modelcard{margin-top:1.6rem; padding:.9rem 1rem; border-radius:16px; border:1px solid var(--line); background:rgba(79,140,255,.07)}
.modelcard small{display:block; color:var(--muted); font-size:.72rem; letter-spacing:.1em}
.modelcard b{display:block; font-family:var(--display); margin:.15rem 0 .35rem; word-break:break-all}
.modelcard .on{display:inline-flex; align-items:center; gap:.4rem; color:var(--mint); font-size:.78rem; font-weight:700; letter-spacing:.08em}
.modelcard .on i{width:8px; height:8px; border-radius:50%; background:var(--mint); animation:ping 1.8s ease-in-out infinite}

/* ---------- hero ---------- */
.hero{text-align:center; margin:.6rem auto 0; max-width:62rem}
.hero-h{font-family:var(--display); font-weight:800; font-size:clamp(2.1rem,4.4vw,3.8rem); line-height:1.1; letter-spacing:-1.2px;
  color:#f4f7ff; animation:rise .8s both}
.hero-h .g1, .hero-h .g2{background-size:200% 100%; -webkit-background-clip:text; background-clip:text; color:transparent; animation:sheen 6s ease-in-out infinite}
.hero-h .g1{background-image:linear-gradient(95deg,#4f8cff,#38d6ff,#4f8cff)}
.hero-h .g2{background-image:linear-gradient(95deg,#8b5cf6,#d08cff,#4f8cff)}
.hero-p{color:#b6c1ee; font-size:1.2rem; margin-top:.8rem; letter-spacing:.4px; animation:rise .8s .12s both}

/* ---------- AI orb with flowing lines ---------- */
.orbcol{margin-top:8.5rem}
.orbwrap{display:flex; align-items:center; width:100%}
.ln{flex:1; min-width:6px; height:2px; opacity:.85; animation:flow .9s linear infinite;
  background:repeating-linear-gradient(90deg,rgba(130,170,255,.95) 0 8px,transparent 8px 16px); background-size:16px 2px}
.ln.l{-webkit-mask-image:linear-gradient(90deg,transparent,#000); mask-image:linear-gradient(90deg,transparent,#000)}
.ln.r{-webkit-mask-image:linear-gradient(90deg,#000,transparent); mask-image:linear-gradient(90deg,#000,transparent)}
.orb{position:relative; flex:0 0 96px; width:96px; height:96px; animation:floaty 5s ease-in-out infinite}
.orb .core{position:absolute; inset:14px; border-radius:50%; display:grid; place-items:center; font-family:var(--display); font-weight:800;
  font-size:1.5rem; color:#fff; text-shadow:0 0 12px rgba(255,255,255,.8);
  background:radial-gradient(circle at 35% 30%,#7fb0ff,#3a5bd9 55%,#1a1f6b);
  box-shadow:0 0 30px rgba(79,140,255,.9), 0 0 70px rgba(139,92,246,.55), inset 0 0 18px rgba(255,255,255,.35)}
.orb .ring{position:absolute; inset:6px; border-radius:50%; border:1.5px solid rgba(120,160,255,.6); animation:pulse 3s ease-out infinite}
.orb .ring.r2{animation-delay:1.5s}
.orb .spin{position:absolute; inset:2px; border-radius:50%; border:2px solid transparent; border-top-color:#38d6ff; border-right-color:#8b5cf6; animation:rot 3.2s linear infinite}
.orb.sm{flex-basis:62px; width:62px; height:62px}
.orb.sm .core{inset:9px; font-size:1rem}
@media (max-width:1000px){.orbcol{display:none}}

/* ---------- input panel (landing) ---------- */
.st-key-analyze{padding:1.5rem 1.6rem 1.3rem; animation:spin 9s linear infinite, rise .8s .2s both}
.panel-h{font-family:var(--display); font-size:1.5rem; font-weight:800; margin:0 0 .2rem}
.panel-s{color:var(--muted); margin-bottom:.6rem}

/* ---------- example chat preview (landing) ---------- */
.demo{padding:1.2rem 1.3rem 1.1rem; animation:spin 9s linear infinite, rise .8s .3s both}
.demo .row{opacity:0; animation:rise .6s forwards}
.demo .d1{animation-delay:.7s}.demo .d2{animation-delay:1.7s}.demo .d3{animation-delay:2.9s}.demo .d4{animation-delay:3.7s}
.fakeinput{display:flex; justify-content:space-between; align-items:center; margin-top:1.1rem; padding:.7rem .7rem .7rem 1.1rem;
  border-radius:999px; border:1px solid var(--line); background:rgba(255,255,255,.04); color:var(--muted)}
.fakeinput .send{width:34px; height:34px; border-radius:50%; display:grid; place-items:center; color:#fff; background:linear-gradient(135deg,var(--blue),var(--violet))}

/* ---------- stat / feature cards ---------- */
.stats{display:grid; grid-template-columns:repeat(4,1fr); gap:.8rem; margin-top:1.1rem}
.stat{display:flex; align-items:center; gap:.65rem; padding:.8rem .85rem; min-width:0; border-radius:16px; border:1px solid var(--line);
  background:rgba(10,16,44,.72); animation:rise .7s both; transition:transform .25s, border-color .25s, box-shadow .25s}
.stat:nth-child(2){animation-delay:.08s}.stat:nth-child(3){animation-delay:.16s}.stat:nth-child(4){animation-delay:.24s}
.stat:hover{transform:translateY(-4px); border-color:rgba(130,165,255,.65); box-shadow:0 14px 40px rgba(79,140,255,.25)}
.stat .ic{flex:0 0 36px; height:36px; border-radius:12px; display:grid; place-items:center; color:#8db8ff; background:rgba(79,140,255,.14)}
.stat .ic svg{width:19px; height:19px}
.stat > div:last-child{min-width:0}
.stat b{display:block; font-size:.92rem; font-weight:600; white-space:nowrap; overflow:hidden; text-overflow:ellipsis}
.stat small{display:block; color:var(--muted); margin-top:.1rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; font-size:.82rem}
.stats.wide{margin-top:1.6rem}
@media (max-width:1100px){.stats{grid-template-columns:repeat(2,1fr)}}

/* ---------- live progress ---------- */
.load{display:grid; place-items:center; min-height:80vh}
.runbox{width:min(580px,100%); padding:1.8rem 1.9rem 1.5rem; border-radius:24px; border:1px solid var(--line);
  background:rgba(8,13,38,.88); backdrop-filter:blur(14px); box-shadow:0 30px 80px rgba(0,0,0,.6), 0 0 60px rgba(79,140,255,.15)}
.runbox .orb{margin:0 auto 1rem}
.run-h{font-family:var(--display); font-weight:800; font-size:1.6rem; margin:0; text-align:center}
.run-s{color:var(--muted); margin:.25rem 0 1.1rem; text-align:center}
.bar{height:5px; border-radius:5px; background:rgba(112,134,255,.2); overflow:hidden; margin-bottom:1.1rem}
.bar i{display:block; height:100%; border-radius:5px; background:linear-gradient(90deg,var(--blue),var(--violet),var(--cyan)); transition:width .6s ease}
.bar.indet i{width:35%; animation:slide 1.4s ease-in-out infinite alternate}
.step{display:flex; gap:.95rem; align-items:flex-start; padding:.75rem 0; opacity:.42; transition:opacity .3s}
.step.done{opacity:.85}
.step.active{opacity:1}
.step + .step{border-top:1px solid rgba(112,134,255,.14)}
.dot{flex:0 0 30px; height:30px; border-radius:50%; display:grid; place-items:center; font-size:.85rem; font-weight:600; border:1.5px solid var(--line); color:var(--muted)}
.step.done .dot{background:linear-gradient(135deg,var(--blue),var(--violet)); border-color:transparent; color:#fff; font-weight:800}
.step.active .dot{border-color:rgba(56,214,255,.25); border-top-color:var(--cyan); animation:rot 1s linear infinite}
.step b{display:block; font-weight:600; font-size:1.05rem}
.step small{display:block; color:var(--muted); margin-top:.1rem; font-size:.9rem}
.step.active small{color:#9fe6ff}
.note{color:var(--muted); font-size:.88rem; margin:.9rem 0 0; text-align:center}

/* ---------- workspace: video card ---------- */
.st-key-vcard{padding:10px}
.st-key-vcard [data-testid="stVideo"], .st-key-vcard video, .st-key-vcard iframe{border-radius:16px; overflow:hidden}
.st-key-vcard [data-testid="stElementContainer"]:has(.vbadge){position:absolute; top:22px; left:22px; z-index:6; width:auto !important}
.vbadge{display:inline-flex; align-items:center; gap:.4rem; padding:.28rem .7rem; border-radius:9px; font-size:.74rem; font-weight:800; letter-spacing:.08em;
  color:#fff; background:rgba(10,16,44,.72); border:1px solid rgba(160,185,255,.55); backdrop-filter:blur(6px)}
.vbadge i{width:7px; height:7px; border-radius:50%; background:var(--mint); animation:ping 1.8s ease-in-out infinite}
.vtitle{font-family:var(--display); font-weight:800; font-size:clamp(1.3rem,2.2vw,1.8rem); letter-spacing:-.4px; line-height:1.2; margin:1rem 0 .2rem; animation:rise .7s both}
.vmeta{color:#a9b6e8; font-size:.9rem}
.vdesc{color:var(--muted); line-height:1.55; margin-top:.5rem; max-width:44rem}

/* ---------- workspace: tabs panel ---------- */
.st-key-results{margin-top:1.1rem; border:1px solid var(--line); border-radius:22px; padding:1.1rem 1.3rem; background:rgba(8,13,38,.78); backdrop-filter:blur(12px)}
.stTabs [data-baseweb="tab"]{color:var(--muted); font-weight:500}
.stTabs [aria-selected="true"]{color:#fff}
.stTabs [data-baseweb="tab-highlight"]{background:linear-gradient(90deg,var(--blue),var(--violet)); height:3px}
.notes-h{font-family:var(--display); font-weight:800; margin:.9rem 0 .2rem}
.notes-h span{color:var(--cyan); font-weight:600; margin-right:.5rem}
.score{font-family:var(--display); font-weight:800; font-size:1.7rem; margin:.4rem 0 1rem}
.transcript{max-height:340px; overflow-y:auto; line-height:1.75; color:#cfd8ff; white-space:pre-wrap; padding-right:.6rem}
.transcript::-webkit-scrollbar{width:6px}.transcript::-webkit-scrollbar-thumb{background:var(--line); border-radius:6px}
.live{display:inline-flex; align-items:center; gap:.45rem; color:var(--mint); font-size:.88rem}
.live i{width:8px; height:8px; border-radius:50%; background:var(--mint); animation:ping 1.7s ease-in-out infinite}
div[role="radiogroup"] label{background:rgba(255,255,255,.04); border:1px solid var(--line); border-radius:12px; padding:.5rem .8rem; margin:.2rem 0; transition:border-color .2s, background .2s}
div[role="radiogroup"] label:hover{border-color:var(--blue); background:rgba(79,140,255,.10)}

/* ---------- chat panel ---------- */
[data-testid="stColumn"]:has(.st-key-chat){position:sticky; top:3.2rem; align-self:flex-start}
.st-key-chat{padding:1.1rem 1.2rem 1rem}
.chat-top{display:flex; align-items:center; gap:.8rem; margin-bottom:.4rem}
.mini-orb{flex:0 0 42px; height:42px; border-radius:50%; display:grid; place-items:center; font-family:var(--display); font-weight:800; color:#fff; font-size:.95rem;
  background:radial-gradient(circle at 35% 30%,#7fb0ff,#3a5bd9 55%,#1a1f6b); box-shadow:0 0 20px rgba(79,140,255,.8); animation:glow 3s ease-in-out infinite}
.chat-h{font-family:var(--display); font-weight:800; font-size:1.2rem; line-height:1.1}
.chat-sub{display:flex; align-items:center; gap:.4rem; color:var(--muted); font-size:.8rem; margin-top:.15rem}
.chat-sub i{width:7px; height:7px; border-radius:50%; background:var(--mint); animation:ping 1.8s ease-in-out infinite}
.empty-chat{color:var(--muted); text-align:center; padding:2.6rem .5rem}
.row{display:flex; gap:.7rem; margin:.85rem 0; align-items:flex-start}
.row.user{flex-direction:row-reverse}
.av{flex:0 0 36px; height:36px; border-radius:50%; display:grid; place-items:center; font-size:.9rem; font-weight:700}
.av.user{background:linear-gradient(135deg,#ffb27a,#ff6fa5); color:#2a0f1c}
.av.bot{background:radial-gradient(circle at 35% 30%,#7fb0ff,#3a5bd9 60%,#1a1f6b); color:#fff; box-shadow:0 0 16px rgba(79,140,255,.6)}
.bub{max-width:82%; padding:.75rem 1rem; border-radius:16px; line-height:1.6; font-size:.95rem; animation:pop .35s ease-out}
.bub.user{background:linear-gradient(135deg,rgba(79,140,255,.92),rgba(139,92,246,.92)); color:#fff; border-top-right-radius:4px; box-shadow:0 8px 24px rgba(79,140,255,.28)}
.bub.bot{background:rgba(255,255,255,.06); border:1px solid var(--line); border-top-left-radius:4px; color:#e4eaff}
.stamp{display:inline-block; margin:.35rem .25rem 0 0; padding:.08rem .55rem; border-radius:999px; font-size:.78rem; font-weight:600;
  color:#a6ebff; background:rgba(56,214,255,.13); border:1px solid rgba(56,214,255,.42)}
.dots span{display:inline-block; width:8px; height:8px; margin:0 3px; border-radius:50%; background:var(--cyan); animation:bounce 1.1s infinite}
.dots span:nth-child(2){animation-delay:.15s}.dots span:nth-child(3){animation-delay:.3s}

/* ---------- widgets ---------- */
.stTextInput input{background:rgba(255,255,255,.05); border:1px solid var(--line); border-radius:999px; color:var(--text); padding:.8rem 1.1rem}
.stTextInput input:focus{border-color:var(--blue); box-shadow:0 0 0 3px rgba(79,140,255,.22), 0 0 24px rgba(79,140,255,.25)}
[data-testid="stForm"]{border:none; padding:0}
.stButton>button, .stDownloadButton>button, [data-testid="stFormSubmitButton"]>button{
  background:linear-gradient(95deg,var(--blue),var(--violet)); color:#fff; font-weight:700; border:none; border-radius:14px; padding:.6rem 1.3rem;
  box-shadow:0 8px 26px rgba(79,140,255,.3); transition:transform .18s, box-shadow .18s, filter .18s}
.stButton>button:hover, .stDownloadButton>button:hover, [data-testid="stFormSubmitButton"]>button:hover{
  transform:translateY(-2px); box-shadow:0 14px 34px rgba(139,92,246,.5); filter:brightness(1.1); color:#fff}
.stButton>button:active{transform:translateY(0) scale(.98)}
.stDownloadButton>button{background:rgba(79,140,255,.10); border:1px solid rgba(130,165,255,.55); box-shadow:0 0 24px rgba(79,140,255,.2)}
.st-key-chat [data-testid="stFormSubmitButton"]>button{width:46px; height:46px; padding:0; border-radius:50%; font-size:1.1rem}
.st-key-sug button, [class*="st-key-src_"] button, [class*="st-key-jump_"] button{
  background:rgba(79,140,255,.10) !important; color:#b9ccff !important; border:1px solid rgba(130,165,255,.4) !important;
  border-radius:999px !important; font-weight:500 !important; box-shadow:none !important; min-height:0 !important; padding:.3rem .8rem !important; font-size:.84rem !important}
.st-key-sug button:hover, [class*="st-key-src_"] button:hover, [class*="st-key-jump_"] button:hover{
  background:rgba(79,140,255,.24) !important; border-color:var(--blue) !important; transform:translateY(-1px) !important}
[class*="st-key-src_"] button, [class*="st-key-jump_"] button{background:rgba(56,214,255,.12) !important; color:#a6ebff !important; border-color:rgba(56,214,255,.45) !important; font-weight:600 !important}
[data-testid="stFileUploaderDropzone"]{background:rgba(79,140,255,.07); border:1.5px dashed rgba(130,165,255,.6); border-radius:16px}
[data-testid="stSidebar"] .stButton>button{width:100%; justify-content:flex-start; text-align:left; background:transparent; color:#c9d3ff; border:1px solid transparent;
  border-radius:12px; padding:.6rem .8rem; font-weight:500; box-shadow:none}
[data-testid="stSidebar"] .stButton>button:hover{background:rgba(79,140,255,.10); border-color:var(--line); transform:translateX(3px); box-shadow:none}
[class*="st-key-nav_on_"] button{background:linear-gradient(90deg,rgba(79,140,255,.25),rgba(139,92,246,.2)) !important; border-color:rgba(130,165,255,.55) !important;
  color:#fff !important; box-shadow:0 0 24px rgba(79,140,255,.25) !important}
.st-key-newbtn button{background:linear-gradient(95deg,var(--blue),var(--violet)) !important; color:#fff !important; font-weight:700 !important;
  justify-content:center !important; box-shadow:0 8px 26px rgba(79,140,255,.35) !important}

/* ---------- make every Streamlit widget readable on the dark background (works with light or dark Streamlit themes) ---------- */
[data-testid="stSidebar"]{color:var(--text)}
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li,
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p, label, .stRadio label p{color:var(--text)}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p{color:var(--muted)}
.brand{color:#f2f5ff}
.modelcard b{color:#fff}
.stTabs [data-baseweb="tab"] [data-testid="stMarkdownContainer"] p{color:var(--muted); font-weight:500}
.stTabs [data-baseweb="tab"][aria-selected="true"] [data-testid="stMarkdownContainer"] p{color:#fff}
.stTabs [data-baseweb="tab-highlight"]{background:linear-gradient(90deg,var(--blue),var(--violet)) !important; height:3px !important}
.stTabs [data-baseweb="tab-border"]{background:rgba(112,134,255,.2) !important}
.stTextInput [data-baseweb="input"], .stTextInput [data-baseweb="base-input"]{background:rgba(255,255,255,.05) !important; border-radius:999px !important; border:1px solid var(--line) !important}
.stTextInput input{color:#fff !important; -webkit-text-fill-color:#fff !important; background:transparent !important}
.stTextInput input::placeholder{color:#7e8bb8 !important; -webkit-text-fill-color:#7e8bb8 !important}
[data-baseweb="select"] > div{background:rgba(255,255,255,.05) !important; border:1px solid var(--line) !important; border-radius:12px !important}
[data-baseweb="select"] *{color:#eaf0ff !important}
[data-baseweb="popover"] [role="listbox"], [data-baseweb="popover"] ul{background:#0b1030 !important}
[data-baseweb="popover"] li{color:#eaf0ff !important}
[data-baseweb="popover"] li:hover{background:rgba(79,140,255,.2) !important}
[data-testid="stFileUploaderDropzone"] small, [data-testid="stFileUploaderDropzone"] span, [data-testid="stFileUploaderDropzone"] div{color:#cfd8ff}
label:has(input[type="radio"]) > div:first-child{background:transparent !important; border:2px solid rgba(160,180,255,.65) !important}
label:has(input[type="radio"]:checked) > div:first-child{background:var(--blue) !important; border-color:var(--blue) !important; box-shadow:0 0 12px rgba(79,140,255,.8)}

/* ---------- same fixes for newer Streamlit versions (they use different internal names) ---------- */
[data-testid="stTab"] [data-testid="stMarkdownContainer"] p{color:var(--muted) !important; font-weight:500}
[data-testid="stTab"][aria-selected="true"] [data-testid="stMarkdownContainer"] p{color:#fff !important}
.react-aria-SelectionIndicator{background:linear-gradient(90deg,var(--blue),var(--violet)) !important; height:3px !important}
[data-testid="stTextInputRootElement"]{background:rgba(255,255,255,.05) !important; border:1px solid var(--line) !important; border-radius:999px !important; transition:box-shadow .2s, border-color .2s}
[data-testid="stTextInputRootElement"]:focus-within{border-color:var(--blue) !important; box-shadow:0 0 0 3px rgba(79,140,255,.22), 0 0 24px rgba(79,140,255,.25)}
[data-testid="stTextInputRootElement"] input{color:#fff !important; -webkit-text-fill-color:#fff !important}
[data-testid="stRadioOption"] > div > div:first-child{background:transparent !important; border:2px solid rgba(160,180,255,.65) !important}
[data-testid="stRadioOption"][data-selected="true"]{border-color:rgba(130,165,255,.7) !important; background:rgba(79,140,255,.14) !important}
[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child{background:var(--blue) !important; border-color:var(--blue) !important; box-shadow:0 0 12px rgba(79,140,255,.8)}
[data-testid="stSelectbox"] [data-baseweb="select"] > div, [data-testid="stSelectbox"] [role="combobox"]{background:rgba(255,255,255,.05) !important; border-color:var(--line) !important; border-radius:12px !important; color:#eaf0ff !important}

[data-testid="stSelectbox"] [role="group"]{background:rgba(255,255,255,.05) !important; border:1px solid var(--line) !important; border-radius:12px !important}
[data-testid="stSelectbox"] input{color:#fff !important; -webkit-text-fill-color:#fff !important; background:transparent !important}
[data-testid="stSelectbox"] button svg{color:#9fb4ff !important; fill:#9fb4ff !important}
[role="listbox"]{background:#0b1030 !important; border:1px solid var(--line) !important}
[role="option"]{color:#eaf0ff !important; background:transparent !important}
[role="option"]:hover, [role="option"][data-focused="true"], [role="option"][aria-selected="true"]{background:rgba(79,140,255,.24) !important}

@media (prefers-reduced-motion: reduce){ *, *::before, *::after{animation:none !important; transition:none !important} }
</style>
"""

st.markdown(FONTS, unsafe_allow_html=True)
st.markdown(CSS, unsafe_allow_html=True)

# ====================================================================== SMALL PIECES
def icon(name):
    paths = {
        "summary": '<path d="M7 3h7l5 5v13H7z"/><path d="M14 3v5h5"/><path d="M10 13h6M10 17h6"/>',
        "chapters": '<path d="M6 4h12v17l-6-4-6 4z"/>',
        "insights": '<path d="M9 18h6M10 21h4"/><path d="M12 3a6 6 0 0 0-3.5 10.9c.6.5 1 1.2 1 2V16h5v-.1c0-.8.4-1.5 1-2A6 6 0 0 0 12 3z"/>',
        "transcript": '<rect x="3" y="5" width="18" height="14" rx="3"/><path d="M7 11h4M7 15h8M14 11h3"/>',
        "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
        "quiz": '<circle cx="12" cy="12" r="9"/><path d="M9.5 9.5a2.5 2.5 0 1 1 3.5 2.3c-.7.4-1 .9-1 1.7"/><path d="M12 17h.01"/>',
    }
    return (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" '
        f'stroke-linecap="round" stroke-linejoin="round">{paths[name]}</svg>'
    )


def stat_cards(items, extra_class=""):
    """items = [(icon_name, title, small_text), ...]. Built on one line: indented HTML would show as a code block."""
    cards = "".join(
        f'<div class="stat"><div class="ic">{icon(ic)}</div><div><b>{html.escape(t)}</b><small>{html.escape(s)}</small></div></div>'
        for ic, t, s in items
    )
    return f'<div class="stats {extra_class}">{cards}</div>'


def orb_html(small=False, with_lines=True):
    left = '<span class="ln l"></span>' if with_lines else ""
    right = '<span class="ln r"></span>' if with_lines else ""
    size = " sm" if small else ""
    return (
        f'<div class="orbwrap">{left}<div class="orb{size}"><span class="ring"></span><span class="ring r2"></span>'
        f'<span class="spin"></span><span class="core">AI</span></div>{right}</div>'
    )


def first_line(text, limit=190):
    for line in str(text).splitlines():
        line = re.sub(r"[*_`#]", "", line).strip().lstrip("-• ").strip()
        if line:
            return line if len(line) <= limit else line[:limit].rstrip() + "…"
    return ""


HERO = (
    '<div class="hero"><div class="hero-h">From Any <span class="g1">Video</span><br>to AI-Powered <span class="g2">Interaction</span></div>'
    '<div class="hero-p">Watch. Understand. Engage.</div></div>'
)

DEMO = (
    '<div class="demo glow">'
    '<div class="chat-top"><div class="mini-orb">AI</div><div><div class="chat-h">AI Chat</div>'
    '<div class="chat-sub"><i></i>Example conversation</div></div></div>'
    '<div class="row user d1"><div class="av user">🧑</div><div class="bub user">What are the main ideas in this lecture?</div></div>'
    '<div class="row bot d2"><div class="av bot">✦</div><div class="bub bot">It covers how models learn from data, why overfitting happens, '
    'and how to deploy a model.<br><span class="stamp">▶ 02:48</span><span class="stamp">▶ 05:30</span></div></div>'
    '<div class="row user d3"><div class="av user">🧑</div><div class="bub user">Quiz me on it</div></div>'
    '<div class="row bot d4"><div class="av bot">✦</div><div class="bub bot"><div class="dots"><span></span><span></span><span></span></div></div></div>'
    '<div class="fakeinput">Ask anything about the video...<span class="send">➤</span></div>'
    "</div>"
)

LANDING_FEATURES = stat_cards(
    [
        ("summary", "AI Summary", "Key points in a minute"),
        ("chapters", "Smart Notes", "By time section"),
        ("clock", "Timestamp Answers", "Click to jump there"),
        ("quiz", "Quiz Generator", "Easy to hard"),
    ],
    "wide",
)

TYPING = '<div class="row"><div class="av bot">✦</div><div class="bub bot"><div class="dots"><span></span><span></span><span></span></div></div></div>'

# ====================================================================== STATE
st.session_state.setdefault("history", [])  # newest first
st.session_state.setdefault("current", None)
st.session_state.setdefault("language", "english")


def open_entry(i):
    st.session_state.current = i


def new_video():
    st.session_state.current = None


def ask_suggestion(text):
    st.session_state.pending_q = text


def seek_to(entry, seconds):
    """Makes the video player start from this second."""
    entry["seek"] = int(seconds)


def retake_quiz(entry):
    entry["quiz_result"] = None
    entry["quiz_round"] = entry.get("quiz_round", 0) + 1


def bubble(role, text):
    safe = html.escape(str(text)).replace("\n", "<br>")
    icon_ = "🧑" if role == "user" else "✦"
    return f'<div class="row {role}"><div class="av {role}">{icon_}</div><div class="bub {role}">{safe}</div></div>'


# ====================================================================== PROGRESS
# The keys below are what run_pipeline() reports through on_progress(step, detail).
STEPS = [
    ("audio", "Preparing the audio", "Downloading or converting, then splitting into parts"),
    ("transcribe", "Writing the transcript", "Turning speech into text"),
    ("summary", "Finding the key points", "Notes for each time section, then the summary"),
    ("index", "Building the search index", "So you can chat with the video"),
]
STEP_KEYS = [key for key, _, _ in STEPS]


def loader_html(active=None, detail=""):
    """HTML for the progress card. active = index of the running step.
    active=None means the pipeline cannot report steps, so show a plain busy bar."""
    # NOTE: built on a single line on purpose; indented lines would be rendered as a code block by markdown.
    orb = orb_html(with_lines=False)
    if active is None:
        return (
            f'<div class="load"><div class="runbox">{orb}'
            '<div class="run-h">Analyzing your video</div>'
            '<div class="run-s">This can take a few minutes for long videos. Keep this tab open.</div>'
            '<div class="bar indet"><i></i></div></div></div>'
        )

    rows = ""
    for i, (_, label, desc) in enumerate(STEPS):
        if i < active:
            state, mark, text = "done", "✓", "Done"
        elif i == active:
            state, mark, text = "active", "", html.escape(detail) if detail else desc
        else:
            state, mark, text = "todo", str(i + 1), desc
        rows += (
            f'<div class="step {state}"><div class="dot">{mark}</div>'
            f"<div><b>{label}</b><small>{text}</small></div></div>"
        )
    pct = int((active + 0.5) / len(STEPS) * 100)
    return (
        f'<div class="load"><div class="runbox">{orb}'
        '<div class="run-h">Analyzing your video</div>'
        f'<div class="run-s">Step {active + 1} of {len(STEPS)}: {STEPS[active][1].lower()}</div>'
        f'<div class="bar"><i style="width:{pct}%"></i></div>'
        f"{rows}"
        '<div class="note">Long videos can take a few minutes. Keep this tab open.</div>'
        "</div></div>"
    )


# ====================================================================== JOB
job = st.session_state.get("job")
if job:
    slot = st.empty()  # this one element is redrawn every time the pipeline moves to a new step

    # works with the old run_pipeline too: live steps only appear once it accepts on_progress
    reports_progress = "on_progress" in inspect.signature(run_pipeline).parameters

    def report(step, detail=""):
        if step in STEP_KEYS:
            slot.markdown(loader_html(STEP_KEYS.index(step), detail), unsafe_allow_html=True)

    slot.markdown(loader_html(0 if reports_progress else None), unsafe_allow_html=True)
    try:
        extra = {"on_progress": report} if reports_progress else {}
        result = run_pipeline(job["source"], job["language"], **extra)
        st.session_state.history.insert(
            0,
            {"label": result.get("title") or job["label"], "result": result, "video": job["video"], "messages": [], "seek": 0},
        )
        st.session_state.current = 0
    except Exception as exc:
        st.session_state.error = f"Could not analyze this video: {exc}"
    st.session_state.pop("job", None)
    st.rerun()

# ====================================================================== SIDEBAR
with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="logo"><svg viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg></div>VideoMind AI</div>',
        unsafe_allow_html=True,
    )
    st.button("＋  New video", key="newbtn", on_click=new_video, use_container_width=True)
    st.markdown('<div class="side-h">YOUR LIBRARY</div>', unsafe_allow_html=True)
    if not st.session_state.history:
        st.caption("Analyzed videos will appear here.")
    for i, e in enumerate(st.session_state.history):
        state = "on" if i == st.session_state.current else "off"
        with st.container(key=f"nav_{state}_{i}"):
            st.button(f"▶  {str(e['label'])[:28]}", key=f"hist_{i}", on_click=open_entry, args=(i,))
    st.markdown(
        f'<div class="modelcard"><small>AI MODEL</small><b>{html.escape(MODEL_NAME)}</b><span class="on"><i></i>ACTIVE</span></div>',
        unsafe_allow_html=True,
    )


# ====================================================================== LANDING
def start_job(source, label, video):
    st.session_state.job = {"source": source, "label": label, "video": video, "language": st.session_state.language}
    st.rerun()


def page_landing():
    if "error" in st.session_state:
        st.error(st.session_state.pop("error"))

    st.markdown(HERO, unsafe_allow_html=True)
    st.markdown("<div style='height:1.6rem'></div>", unsafe_allow_html=True)

    col_a, col_orb, col_chat = st.columns([1.1, 0.3, 1.0], gap="small")

    with col_a:
        with st.container(key="analyze"):
            st.markdown(
                '<div class="panel-h">Start with a video</div>'
                '<div class="panel-s">Pick a source, choose the spoken language, and press Analyze.</div>',
                unsafe_allow_html=True,
            )
            st.session_state.language = st.radio(
                "Spoken language",
                ["english", "hinglish"],
                index=["english", "hinglish"].index(st.session_state.language),
                horizontal=True,
            )
            t_url, t_file = st.tabs(["YouTube link", "Upload a video"])
            with t_url:
                c1, c2 = st.columns([3, 1.2])
                url = c1.text_input("link", placeholder="https://www.youtube.com/watch?v=...", label_visibility="collapsed")
                if c2.button("Analyze", key="go_url", use_container_width=True):
                    if url.strip():
                        start_job(url.strip(), "YouTube video", url.strip())
                    else:
                        st.warning("Paste a YouTube link first.")
            with t_file:
                up = st.file_uploader(
                    "video",
                    type=["mp4", "mov", "mkv", "avi", "webm", "mp3", "wav", "m4a"],
                    label_visibility="collapsed",
                )
                if st.button("Analyze file", key="go_file"):
                    if up is None:
                        st.warning("Choose a video file first.")
                    else:
                        suffix = os.path.splitext(up.name)[1]
                        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                            tmp.write(up.getbuffer())
                        start_job(tmp.name, up.name, tmp.name)

    with col_orb:
        st.markdown(f'<div class="orbcol">{orb_html()}</div>', unsafe_allow_html=True)

    with col_chat:
        st.markdown(DEMO, unsafe_allow_html=True)

    st.markdown(LANDING_FEATURES, unsafe_allow_html=True)


# ====================================================================== WORKSPACE
def render_notes(entry, res):
    for i, n in enumerate(res["notes"]):
        st.markdown(
            f'<div class="notes-h"><span>{format_time(n["start"])} – {format_time(n["end"])}</span>{html.escape(n["heading"])}</div>',
            unsafe_allow_html=True,
        )
        st.markdown("\n".join(f"- {p}" for p in n["points"]))
        with st.container(key=f"jump_n{i}"):
            st.button(
                f"▶ Watch from {format_time(n['start'])}",
                key=f"jump_btn_{i}",
                on_click=seek_to,
                args=(entry, n["start"]),
            )


def render_quiz(entry, res):
    vid = res["video_id"]
    c1, c2, c3 = st.columns([1, 1, 1])
    count = c1.selectbox("Questions", [3, 5, 8, 10], index=1, key=f"qn_{vid}")
    level = c2.selectbox("Difficulty", ["Easy", "Medium", "Hard"], index=1, key=f"qd_{vid}")
    c3.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
    if c3.button("Generate quiz", key=f"qgen_{vid}", use_container_width=True):
        with st.spinner("Writing your questions..."):
            try:
                entry["quiz"] = generate_quiz(res["blocks"], count, level.lower())
                entry["quiz_result"] = None
                entry["quiz_round"] = entry.get("quiz_round", 0) + 1
            except Exception as exc:
                st.error(f"Could not make the quiz: {exc}")

    quiz = entry.get("quiz")
    if not quiz:
        st.caption("Choose how many questions you want and how hard they should be, then press Generate quiz.")
        return

    rnd = entry.get("quiz_round", 0)
    result = entry.get("quiz_result")

    if result is None:
        with st.form(f"quizform_{vid}_{rnd}"):
            answers = []
            for i, q in enumerate(quiz):
                st.markdown(f"**{i + 1}. {q['question']}**")
                answers.append(
                    st.radio("answer", q["options"], index=None, key=f"qa_{vid}_{rnd}_{i}", label_visibility="collapsed")
                )
            submitted = st.form_submit_button("Check answers")
        if submitted:
            entry["quiz_result"] = answers
            st.rerun()
        return

    score = sum(1 for q, a in zip(quiz, result) if a == q["options"][q["answer_index"]])
    st.markdown(f'<div class="score">Score: {score} / {len(quiz)}</div>', unsafe_allow_html=True)
    for i, (q, a) in enumerate(zip(quiz, result)):
        correct = q["options"][q["answer_index"]]
        ok = a == correct
        st.markdown(f"**{i + 1}. {q['question']}**")
        st.markdown(
            f"{'✅' if ok else '❌'} Your answer: {a if a else 'not answered'}"
            + ("" if ok else f"  \nCorrect answer: **{correct}**")
        )
        if q["explanation"]:
            st.caption(q["explanation"])
        with st.container(key=f"jump_q{i}"):
            st.button(
                f"▶ Review {format_time(q['start'])}",
                key=f"qj_{vid}_{rnd}_{i}",
                on_click=seek_to,
                args=(entry, q["start"]),
            )
    st.button("Retake this quiz", key=f"qretake_{vid}_{rnd}", on_click=retake_quiz, args=(entry,))


def render_messages(entry):
    for i, m in enumerate(entry["messages"]):
        st.markdown(bubble(m["role"], m["text"]), unsafe_allow_html=True)
        sources = m.get("sources") or []
        if sources:
            with st.container(key=f"src_{i}"):
                n_src = min(len(sources), 4)
                cols = st.columns([1] * n_src + [max(1, 5 - n_src)])
                for j, (col, s) in enumerate(zip(cols, sources)):
                    col.button(
                        f"▶ {format_time(s['start'])}",
                        key=f"srcb_{i}_{j}",
                        help=f"{s['time']}: {s['text'][:220]}",
                        on_click=seek_to,
                        args=(entry, s["start"]),
                    )


def page_workspace(entry):
    res = entry["result"]
    words = len(res["transcript"].split())
    notes = res.get("notes", [])
    points = sum(len(n["points"]) for n in notes)
    seconds = res["segments"][-1]["end"] if res.get("segments") else words / 2.5
    language = st.session_state.language.title()

    left, mid, right = st.columns([1.3, 0.22, 1.0], gap="small")

    with left:
        if entry["video"]:
            with st.container(key="vcard"):
                st.markdown('<span class="vbadge"><i></i>AI ANALYZED</span>', unsafe_allow_html=True)
                st.video(entry["video"], start_time=int(entry.get("seek", 0)))

        info_l, info_r = st.columns([2.6, 1.2])
        with info_l:
            st.markdown(
                f'<div class="vtitle">{html.escape(str(res["title"]))}</div>'
                f'<div class="vmeta">{format_time(seconds)} · {language} · {len(notes)} sections</div>'
                f'<div class="vdesc">{html.escape(first_line(res["summary"]))}</div>',
                unsafe_allow_html=True,
            )
        with info_r:
            st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)
            notes_file = f"# {res['title']}\n\n## Summary\n{res['summary']}\n\n## Notes by time\n{res['notes_md']}\n"
            st.download_button("⬇  Download notes", notes_file, file_name="video-notes.md", mime="text/markdown", use_container_width=True)

        st.markdown(
            stat_cards(
                [
                    ("summary", "Summary", "Generated"),
                    ("chapters", "Chapters", f"{len(notes)} sections"),
                    ("insights", "Insights", f"{points} points"),
                    ("transcript", "Transcript", f"{words:,} words"),
                ]
            ),
            unsafe_allow_html=True,
        )

        with st.container(key="results"):
            t1, t2, t3, t4 = st.tabs(["Summary", "Notes", "Quiz", "Transcript"])
            with t1:
                st.markdown(res["summary"])
            with t2:
                render_notes(entry, res)
            with t3:
                render_quiz(entry, res)
            with t4:
                st.markdown(
                    '<span class="live"><i></i>Search index ready</span>'
                    f'<div class="transcript" style="margin-top:.7rem">{html.escape(res["timed_transcript"])}</div>',
                    unsafe_allow_html=True,
                )

    with mid:
        st.markdown(f'<div class="orbcol" style="margin-top:7rem">{orb_html(small=True)}</div>', unsafe_allow_html=True)

    with right:
        with st.container(key="chat"):
            st.markdown(
                '<div class="chat-top"><div class="mini-orb">AI</div><div><div class="chat-h">AI Chat</div>'
                f'<div class="chat-sub"><i></i>Online · {html.escape(MODEL_NAME)}</div></div></div>',
                unsafe_allow_html=True,
            )
            box = st.container(height=500, border=False)
            with box:
                if not entry["messages"]:
                    st.markdown(
                        '<div class="empty-chat">Ask a question and the answer comes from this video, with timestamps.<br>Try one of the ideas below.</div>',
                        unsafe_allow_html=True,
                    )
                render_messages(entry)

            ideas = (
                [
                    ("Quick summary", "Summarize this in 3 points"),
                    ("Key takeaways", "What are the key takeaways?"),
                    ("First 2 min", "What is said between 00:00 and 02:00?"),
                ]
                if not entry["messages"]
                else [
                    ("Tell me more", "Tell me more about that"),
                    ("Summarize", "Summarize this video in 3 points"),
                    ("Key takeaways", "What are the key takeaways?"),
                ]
            )
            with st.container(key="sug"):
                for col, (n, (label, query)) in zip(st.columns(3), enumerate(ideas)):
                    col.button(label, key=f"s_{n}", on_click=ask_suggestion, args=(query,), use_container_width=True)

            with st.form("chat_form", clear_on_submit=True, border=False):
                c1, c2 = st.columns([6, 1])
                q = c1.text_input("q", placeholder="Ask anything about this video...", label_visibility="collapsed")
                sent = c2.form_submit_button("➤")

        question = st.session_state.pop("pending_q", None) or (q.strip() if sent and q.strip() else None)
        if question:
            with box:
                st.markdown(bubble("user", question), unsafe_allow_html=True)
                wait = st.empty()
                wait.markdown(TYPING, unsafe_allow_html=True)
                history = [("user" if m["role"] == "user" else "assistant", m["text"]) for m in entry["messages"]]
                try:
                    reply = ask_question(res["rag_chain"], question, history)
                except Exception as exc:
                    reply = {"answer": f"Something went wrong while answering: {exc}", "sources": []}
                wait.empty()
            entry["messages"] += [
                {"role": "user", "text": question, "sources": []},
                {"role": "bot", "text": reply["answer"], "sources": reply["sources"]},
            ]
            st.rerun()


# ====================================================================== ROUTER
cur = st.session_state.current
if cur is None:
    page_landing()
else:
    page_workspace(st.session_state.history[cur])

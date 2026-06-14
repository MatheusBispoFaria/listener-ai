# =============================================================================
# TOTVS · Intelligence Hub — Análise de Transcrições Comerciais
# dash.py  |  Sprint DataScience
# =============================================================================
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import json
import os
import re
import hashlib
from sklearn.feature_extraction.text import TfidfVectorizer
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from wordcloud import WordCloud

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TOTVS · Intelligence Hub",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Paleta e tipografia — respeita tema claro/escuro do Streamlit
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Fundo geral: respeita o tema escolhido pelo usuário ── */
/* NÃO forçamos cor de fundo nem de texto — deixamos o Streamlit controlar */

/* ── Cards de métricas ──────────────────────────────────── */
[data-testid="stMetricValue"]  { font-family: 'JetBrains Mono', monospace; font-size: 2rem; color: #58a6ff; }
[data-testid="stMetricLabel"]  { font-size: 0.75rem; text-transform: uppercase; letter-spacing: .08em; opacity: 0.7; }
[data-testid="stMetricDelta"]  { font-family: 'JetBrains Mono', monospace; }

/* ── Tabs ────────────────────────────────────────────────── */
button[data-baseweb="tab"] { font-size: .85rem; font-weight: 600; letter-spacing: .04em; }
button[data-baseweb="tab"][aria-selected="true"] { color: #58a6ff; border-bottom-color: #58a6ff !important; }

/* ── Expanders e divisores ──────────────────────────────── */
.streamlit-expanderHeader { font-weight: 600; }

/* ── Badges de padrão ───────────────────────────────────── */
.badge-opp  { background:#1a3a2a; color:#3fb950; border:1px solid #238636; border-radius:6px; padding:2px 10px; font-size:.78rem; font-weight:600; }
.badge-risk { background:#3a1a1a; color:#f85149; border:1px solid #da3633; border-radius:6px; padding:2px 10px; font-size:.78rem; font-weight:600; }
.badge-warn { background:#2a2a1a; color:#d29922; border:1px solid #9e6a03; border-radius:6px; padding:2px 10px; font-size:.78rem; font-weight:600; }
.badge-neutral { background:rgba(139,148,158,.15); color:#8b949e; border:1px solid rgba(139,148,158,.3); border-radius:6px; padding:2px 10px; font-size:.78rem; font-weight:600; }

/* ── Card de reunião: adapta ao tema claro/escuro ────────── */
.meeting-card {
    border: 1px solid rgba(128,128,128,.25);
    border-radius: 10px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
    background: rgba(128,128,128,.05);
}
.meeting-card:hover { border-color: #388bfd66; background: rgba(88,166,255,.04); }

/* ── Cabeçalho hero ─────────────────────────────────────── */
.hero-title { font-size:1.9rem; font-weight:700; letter-spacing:-.02em; }
.hero-sub   { font-size:.95rem; opacity:.65; margin-top:-.4rem; margin-bottom:1.5rem; }

/* ── Sidebar seção ──────────────────────────────────────── */
.sidebar-section { font-size:.7rem; text-transform:uppercase; letter-spacing:.12em; color:#58a6ff; font-weight:700; margin:1rem 0 .4rem; }

/* ── Tooltip de versão simulada ─────────────────────────── */
.sim-badge {
    display: inline-block;
    width: 14px; height: 14px;
    border-radius: 50%;
    background: rgba(88,166,255,.18);
    border: 1px solid rgba(88,166,255,.4);
    color: #58a6ff;
    font-size: .65rem;
    font-weight: 700;
    text-align: center;
    line-height: 13px;
    cursor: default;
    margin-left: 6px;
    vertical-align: middle;
    position: relative;
}
.sim-badge::after {
    content: attr(data-tip);
    position: absolute;
    bottom: 120%;
    left: 50%;
    transform: translateX(-50%);
    background: rgba(22,27,34,.97);
    color: #c9d1d9;
    border: 1px solid rgba(88,166,255,.3);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: .72rem;
    font-weight: 400;
    white-space: nowrap;
    pointer-events: none;
    opacity: 0;
    transition: opacity .2s;
    z-index: 999;
}
.sim-badge:hover::after { opacity: 1; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# CAMINHOS
# ─────────────────────────────────────────────────────────────────────────────
CAMINHO_DICIONARIO = 'dicionario_termos.json'
CAMINHO_JSON       = 'ANON_transcricao.json'
CAMINHO_CSV        = 'reunioes_transcricoes_mockado.csv'

# ─────────────────────────────────────────────────────────────────────────────
# GESTÃO DO DICIONÁRIO
# ─────────────────────────────────────────────────────────────────────────────
def carregar_dicionario() -> dict:
    if not os.path.exists(CAMINHO_DICIONARIO):
        st.error(f"Arquivo '{CAMINHO_DICIONARIO}' não encontrado.")
        st.stop()
    with open(CAMINHO_DICIONARIO, 'r', encoding='utf-8') as f:
        return json.load(f)

def salvar_dicionario(dic: dict) -> None:
    with open(CAMINHO_DICIONARIO, 'w', encoding='utf-8') as f:
        json.dump(dic, f, ensure_ascii=False, indent=4)

def adicionar_termo(termo: str, categoria: str) -> str:
    """Retorna 'ok', 'duplicado' ou 'categoria_invalida'."""
    dic = carregar_dicionario()
    if categoria not in dic:
        return 'categoria_invalida'
    termo = termo.strip().lower()
    if termo in [t.lower() for t in dic[categoria]]:
        return 'duplicado'
    dic[categoria].append(termo)
    salvar_dicionario(dic)
    return 'ok'

def remover_termo(termo: str, categoria: str) -> bool:
    dic = carregar_dicionario()
    lista = dic.get(categoria, [])
    nova = [t for t in lista if t.lower() != termo.lower()]
    if len(nova) == len(lista):
        return False
    dic[categoria] = nova
    salvar_dicionario(dic)
    return True

# ─────────────────────────────────────────────────────────────────────────────
# MOTOR NLP
# ─────────────────────────────────────────────────────────────────────────────
class AnalisadorTranscricoes:
    STOP_WORDS_PT = {
        'o','a','os','as','de','do','da','dos','das','em','um','uma',
        'com','para','que','ao','se','mas','eles','esta','está','na',
        'no','nas','nos','por','como','não','é','são','foi','ser',
        'ter','já','eu','você','ele','ela','nós','eles','isso','este',
        'esse','aquele','muito','mais','menos','até','então','quando',
        'onde','pois','porque','assim','bem','só','aqui','lá','vai',
        'ir','ter','haver','tá','né','aí','pra'
    }
    NEGACOES = {'não', 'nunca', 'jamais', 'nem', 'tampouco', 'nenhum', 'nada'}

    def __init__(self, dicionario: dict):
        self.dicionario = dicionario

    # ── Extração principal ────────────────────────────────────────────────────
    def processar(self, texto: str) -> dict:
        if not isinstance(texto, str) or not texto.strip():
            texto = ""
        tl = texto.lower()

        # 1. Frequências com janela de negação
        freq = {cat: 0 for cat in self.dicionario}
        acertos = {cat: [] for cat in self.dicionario}

        for cat, termos in self.dicionario.items():
            for termo in termos:
                padrao = r'\b' + re.escape(termo.lower()) + r'\b'
                for m in re.finditer(padrao, tl):
                    janela = tl[max(0, m.start()-50):m.start()]
                    palavras_janela = re.findall(r'\b\w+\b', janela)[-4:]
                    if not self.NEGACOES.intersection(palavras_janela):
                        freq[cat] += 1
                        acertos[cat].append(termo)

        # 2. Índices
        upsell     = freq.get("Upsell", 0)
        produtos   = freq.get("Produtos TOTVS", 0)
        churn      = freq.get("Risco de Churn", 0)
        concorr    = freq.get("Concorrência", 0)
        financeiro = freq.get("Gatilhos Financeiros", 0)
        pessoas    = freq.get("Pessoas e Áreas", 0)

        # Normalizado pela densidade: evita inflação em transcrições longas
        n_palavras = max(100, len(re.findall(r'\b\w+\b', tl)))

        def score_norm(ocorr: int, peso: float) -> float:
            densidade = (ocorr / n_palavras) * 1000
            return min(100.0, densidade * peso)

        idx_oportunidade = round(min(100.0,
            score_norm(upsell, 18) +
            score_norm(produtos, 8) +
            score_norm(financeiro, 4)
        ), 1)
        idx_risco = round(min(100.0,
            score_norm(churn, 22) +
            score_norm(concorr, 18) +
            score_norm(financeiro, 5)
        ), 1)

        # 3. Padrões linguísticos compostos
        padroes = []
        if pessoas > 0 and (churn > 0 or concorr > 0):
            padroes.append(("risk", "Risco Crítico c/ Stakeholder"))
        if produtos > 0 and upsell > 0:
            padroes.append(("opp",  "Oportunidade Cross-Sell"))
        if financeiro > 0 and concorr > 0:
            padroes.append(("warn", "Disputa Comercial por Preço"))
        if upsell > 0 and churn == 0 and concorr == 0:
            padroes.append(("opp",  "Pipeline de Expansão Limpo"))
        if churn > 2:
            padroes.append(("risk", "Churn Iminente"))
        if not padroes:
            padroes.append(("neutral", "Padrão Operacional"))

        # 4. Contagem de locutores únicos
        locutores = len(set(re.findall(r'\[LOCUTOR\s*(\d+)\]', texto)))

        # 5. Palavras úteis (sem stop e sem tokens anon)
        tokens_brutos = re.findall(r'\b[a-záéíóúâêîôûãõàèìòùç]{3,}\b', tl)
        tokens_limpos = [t for t in tokens_brutos if t not in self.STOP_WORDS_PT and not t.startswith('[')]
        total_tokens  = len(tokens_limpos)

        return {
            "freq":             freq,
            "acertos":          acertos,
            "idx_oportunidade": idx_oportunidade,
            "idx_risco":        idx_risco,
            "padroes":          padroes,
            "locutores":        locutores,
            "total_tokens":     total_tokens,
        }

    # ── TF-IDF para novos termos ──────────────────────────────────────────────
    def sugerir_termos_tfidf(self, textos: list[str], top_n: int = 10) -> pd.DataFrame:
        corpus = [str(t) for t in textos if str(t).strip()]
        if not corpus:
            return pd.DataFrame(columns=['termo', 'score_tfidf'])

        termos_conhecidos = {t.lower() for lista in self.dicionario.values() for t in lista}
        stop = list(self.STOP_WORDS_PT)

        try:
            vec = TfidfVectorizer(stop_words=stop, ngram_range=(1, 2), min_df=3, max_features=5000)
            mat = vec.fit_transform(corpus)
            nomes = vec.get_feature_names_out()
            scores = mat.sum(axis=0).A1
            df = (pd.DataFrame({'termo': nomes, 'score_tfidf': scores})
                    .sort_values('score_tfidf', ascending=False))
            # Filtrar: não conhecidos, não tokens [PESSOA] etc, letras apenas
            mascara = (
                ~df['termo'].isin(termos_conhecidos) &
                df['termo'].str.match(r'^[a-záéíóúâêîôûãõàèìòùç ]+$')
            )
            return df[mascara].head(top_n).reset_index(drop=True)
        except Exception:
            return pd.DataFrame(columns=['termo', 'score_tfidf'])


# ─────────────────────────────────────────────────────────────────────────────
# INGESTÃO E DEDUPLICAÇÃO DE DADOS
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Carregando e processando dados…")
def carregar_dados() -> pd.DataFrame:
    erros = []

    # ── 1. CSV ────────────────────────────────────────────────────────────────
    if not os.path.exists(CAMINHO_CSV):
        st.error(f"Arquivo '{CAMINHO_CSV}' não encontrado.")
        st.stop()

    df_csv = pd.read_csv(CAMINHO_CSV, encoding='utf-8')
    df_csv['ID_MEETING'] = df_csv['ID_MEETING'].astype(str).str.strip()
    # Remove duplicatas exatas pelo ID no CSV (defensivo)
    n_antes = len(df_csv)
    df_csv = df_csv.drop_duplicates(subset=['ID_MEETING'], keep='first')
    if len(df_csv) < n_antes:
        erros.append(f"CSV: {n_antes - len(df_csv)} registros duplicados removidos.")

    # ── 2. JSON ───────────────────────────────────────────────────────────────
    df_json = pd.DataFrame()
    if os.path.exists(CAMINHO_JSON):
        linhas = []
        with open(CAMINHO_JSON, 'r', encoding='utf-8') as f:
            for i, linha in enumerate(f, 1):
                linha = linha.strip()
                if not linha:
                    continue
                try:
                    linhas.append(json.loads(linha))
                except json.JSONDecodeError:
                    erros.append(f"JSON linha {i}: parse error ignorado.")

        if linhas:
            df_json = pd.DataFrame(linhas)
            df_json['ID_MEETING'] = df_json['ID_MEETING'].astype(str).str.strip()

            # Deduplicação robusta: hash do conteúdo da transcrição
            if 'ANON_TRANSCRICAO' in df_json.columns:
                df_json['_hash'] = df_json['ANON_TRANSCRICAO'].apply(
                    lambda t: hashlib.md5(str(t).encode()).hexdigest()
                )
                n_antes = len(df_json)
                df_json = df_json.drop_duplicates(subset=['ID_MEETING', '_hash'], keep='first')
                df_json.drop(columns=['_hash'], inplace=True)
                removidos = n_antes - len(df_json)
                if removidos:
                    erros.append(f"JSON: {removidos} registros duplicados (mesmo ID + transcrição idêntica) removidos.")

    # ── 3. Merge estratégico ──────────────────────────────────────────────────
    # Prioridade: CSV fornece metadados canônicos. JSON complementa com IDs extras.
    ids_csv = set(df_csv['ID_MEETING'])

    # Reuniões exclusivas do JSON (não presentes no CSV)
    if not df_json.empty and 'ANON_TRANSCRICAO' in df_json.columns:
        df_json_extra = df_json[~df_json['ID_MEETING'].isin(ids_csv)].copy()
        df_json_extra = df_json_extra.drop_duplicates(subset=['ID_MEETING'], keep='first')

        # Padronizar colunas para o merge
        col_fat = 'FAIXA_FATURAMENTO_CLIENTE_EC' if 'FAIXA_FATURAMENTO_CLIENTE_EC' in df_json_extra.columns else None
        if col_fat:
            df_json_extra = df_json_extra.rename(columns={col_fat: 'FAIXA_FATURAMENTO_CLIENTE'})

        df_completo = pd.concat([df_csv, df_json_extra], ignore_index=True, sort=False)
    else:
        df_completo = df_csv.copy()

    # ── 4. Consolidar transcrições agrupadas (mesmo ID, textos distintos) ─────
    # (caso ainda existam múltiplas transcrições para 1 ID após deduplicação)
    if 'ANON_TRANSCRICAO' in df_completo.columns:
        # Agrupar transcrição; manter primeira ocorrência dos metadados
        meta_cols = [c for c in df_completo.columns if c != 'ANON_TRANSCRICAO']
        df_meta   = df_completo[meta_cols].drop_duplicates(subset=['ID_MEETING'], keep='first')
        df_texto  = (df_completo.groupby('ID_MEETING')['ANON_TRANSCRICAO']
                                .apply(lambda x: '\n'.join(x.dropna().astype(str).unique()))
                                .reset_index())
        df_completo = pd.merge(df_meta, df_texto, on='ID_MEETING', how='inner')

    # ── 5. Conversão de duração para minutos ──────────────────────────────────
    def duracao_para_min(d):
        try:
            partes = str(d).strip().split(':')
            if len(partes) == 3:
                return int(partes[0]) * 60 + int(partes[1]) + int(partes[2]) / 60
            elif len(partes) == 2:
                return int(partes[0]) + int(partes[1]) / 60
        except Exception:
            pass
        return None

    if 'DURACAO_MEETING' in df_completo.columns:
        df_completo['duracao_min'] = df_completo['DURACAO_MEETING'].apply(duracao_para_min)

    # ── 6. Parse de data ──────────────────────────────────────────────────────
    if 'DT_MEETING' in df_completo.columns:
        df_completo['DT_MEETING'] = pd.to_datetime(df_completo['DT_MEETING'], errors='coerce')
        df_completo['mes_meeting'] = df_completo['DT_MEETING'].dt.to_period('M').astype(str)

    # ── 7. Renomear para nomes internos ──────────────────────────────────────
    df_completo.rename(columns={
        'ANON_TRANSCRICAO':       'texto',
        'NOME_UNIDADE':           'cliente',
        'ID_MEETING':             'id_reuniao',
        'NOTA_NPS':               'nps',
        'TP_RECURSO':             'tipo_recurso',
        'STATUS_MEETING':         'status',
        'FORMATO_MEETING':        'formato',
        'NOME_SEGMENTO':          'segmento',
        'FAIXA_FATURAMENTO_CLIENTE': 'faixa_fat',
        'UF':                     'uf',
        'CNAE':                   'cnae',
    }, inplace=True)

    # ── 8. Forçar tipos numéricos nas colunas de métrica ─────────────────────
    for col_num in ['nps', 'duracao_min']:
        if col_num in df_completo.columns:
            df_completo[col_num] = pd.to_numeric(df_completo[col_num], errors='coerce')

    # Armazenar avisos de carga para exibir depois
    df_completo.attrs['erros_carga'] = erros
    return df_completo


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE DE ANÁLISE
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Executando motor de inteligência…", hash_funcs={dict: lambda d: json.dumps(d, sort_keys=True)})
def executar_pipeline(df_base: pd.DataFrame, dicionario: dict) -> pd.DataFrame:
    analisador = AnalisadorTranscricoes(dicionario)
    resultados = []
    for _, row in df_base.iterrows():
        res = analisador.processar(row.get('texto', ''))
        flat = {
            'id_reuniao':        row['id_reuniao'],
            'idx_oportunidade':  res['idx_oportunidade'],
            'idx_risco':         res['idx_risco'],
            'padroes':           res['padroes'],
            'locutores':         res['locutores'],
            'total_tokens':      res['total_tokens'],
        }
        for cat, cnt in res['freq'].items():
            flat[f"freq_{cat}"] = cnt
        for cat, hits in res['acertos'].items():
            flat[f"hits_{cat}"] = ', '.join(sorted(set(hits))) if hits else ''
        resultados.append(flat)

    df_res = pd.DataFrame(resultados)
    return pd.merge(df_base, df_res, on='id_reuniao', how='inner')


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS DE VISUALIZAÇÃO
# ─────────────────────────────────────────────────────────────────────────────
CORES = {
    'azul':     '#58a6ff',
    'verde':    '#3fb950',
    'vermelho': '#f85149',
    'amarelo':  '#d29922',
    'roxo':     '#bc8cff',
    'cinza':    '#8b949e',
    'fundo':    '#0d1117',
    'card':     '#161b22',
    'borda':    '#21262d',
}

LAYOUT_BASE = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(family='Inter', size=12),          # cor omitida → herda do tema
    margin=dict(t=48, b=32, l=16, r=16),
    hoverlabel=dict(
        bgcolor='rgba(22,27,34,.95)',
        bordercolor='rgba(88,166,255,.4)',
        font=dict(family='Inter', size=12, color='#e6edf3'),
    ),
)

def badge_html(tipo: str, texto: str) -> str:
    return f'<span class="badge-{tipo}">{texto}</span>'

def cor_idx(valor: float, invertido=False) -> str:
    if invertido:
        if valor >= 60: return CORES['vermelho']
        if valor >= 30: return CORES['amarelo']
        return CORES['verde']
    else:
        if valor >= 60: return CORES['verde']
        if valor >= 30: return CORES['amarelo']
        return CORES['cinza']


# ─────────────────────────────────────────────────────────────────────────────
# CARREGAMENTO GLOBAL
# ─────────────────────────────────────────────────────────────────────────────
dicionario = carregar_dicionario()
df_base    = carregar_dados()

# Avisos de carga
for aviso in df_base.attrs.get('erros_carga', []):
    st.toast(aviso, icon="⚠️")

analisador = AnalisadorTranscricoes(dicionario)

# Pipeline NLP (cacheado)
df = executar_pipeline(df_base, dicionario)

# TF-IDF (cacheado implicitamente via st.cache_data do pipeline)
termos_tfidf = pd.DataFrame(columns=['termo', 'score_tfidf'])
if 'texto' in df.columns and len(df) > 0:
    termos_tfidf = analisador.sugerir_termos_tfidf(df['texto'].tolist(), top_n=15)



## Word cloud is rendered inside the dashboard tabs below (see tab_visao)
# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📡 Intelligence Hub")
    st.markdown(f"<div style='color:#8b949e;font-size:.8rem;margin-top:-.5rem;margin-bottom:1rem;'>{len(df)} reuniões processadas</div>", unsafe_allow_html=True)

    # ── Filtros ───────────────────────────────────────────────────────────────
    st.markdown('<div class="sidebar-section">Filtros</div>', unsafe_allow_html=True)

    filtro_segmento = st.multiselect(
        "Segmento",
        options=sorted(df['segmento'].dropna().unique()) if 'segmento' in df.columns else [],
        default=[],
        placeholder="Todos os segmentos",
    )
    filtro_tipo = st.multiselect(
        "Tipo de Recurso",
        options=sorted(df['tipo_recurso'].dropna().unique()) if 'tipo_recurso' in df.columns else [],
        default=[],
        placeholder="Todos os tipos",
    )
    filtro_formato = st.multiselect(
        "Formato",
        options=sorted(df['formato'].dropna().unique()) if 'formato' in df.columns else [],
        default=[],
        placeholder="Todos os formatos",
    )

    risco_min, risco_max = st.slider("Índice de Risco (mín / máx)", 0, 100, (0, 100))

    # ── Dicionário ───────────────────────────────────────────────────────────
    st.markdown(
        '<div class="sidebar-section">Dicionário de Termos'
        '<span class="sim-badge" data-tip="Versão simulada — integração com Java em breve">i</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    for cat, termos in dicionario.items():
        with st.expander(f"{cat}  ·  {len(termos)} termos"):
            for t in sorted(termos):
                col_t, col_x = st.columns([5, 1])
                col_t.caption(t)
                if col_x.button("✕", key=f"rm_{cat}_{t}", help=f"Remover '{t}'"):
                    remover_termo(t, cat)
                    st.cache_data.clear()
                    st.rerun()

    st.markdown('<div class="sidebar-section">Adicionar Termo Manual</div>', unsafe_allow_html=True)
    novo_termo = st.text_input("Novo termo", placeholder="ex: módulo fiscal")
    nova_cat   = st.selectbox("Categoria", list(dicionario.keys()), key="cat_manual")
    if st.button("➕ Adicionar", use_container_width=True):
        if novo_termo.strip():
            res = adicionar_termo(novo_termo, nova_cat)
            if res == 'ok':
                st.success(f"'{novo_termo.strip()}' adicionado.")
                st.cache_data.clear()
                st.rerun()
            elif res == 'duplicado':
                st.warning("Termo já existe nessa categoria.")
        else:
            st.error("Digite um termo antes de adicionar.")

    # ── TF-IDF ────────────────────────────────────────────────────────────────
    st.markdown('<div class="sidebar-section">Sugestões TF-IDF</div>', unsafe_allow_html=True)

    if not termos_tfidf.empty:
        termo_sel = st.selectbox(
            "Termos emergentes",
            options=termos_tfidf['termo'].tolist(),
            format_func=lambda t: f"{t}  ({termos_tfidf[termos_tfidf['termo']==t]['score_tfidf'].values[0]:.1f})"
        )
        cat_tfidf = st.selectbox("Categoria destino", list(dicionario.keys()), key="cat_tfidf")
        if st.button("✅ Confirmar sugestão", use_container_width=True):
            res = adicionar_termo(termo_sel, cat_tfidf)
            if res == 'ok':
                st.success(f"'{termo_sel}' integrado.")
                st.cache_data.clear()
                st.rerun()
            else:
                st.warning("Termo já mapeado.")
    else:
        st.info("Nenhum termo emergente detectado.")


# ─────────────────────────────────────────────────────────────────────────────
# APLICAR FILTROS
# ─────────────────────────────────────────────────────────────────────────────
df_f = df.copy()

if filtro_segmento and 'segmento' in df_f.columns:
    df_f = df_f[df_f['segmento'].isin(filtro_segmento)]
if filtro_tipo and 'tipo_recurso' in df_f.columns:
    df_f = df_f[df_f['tipo_recurso'].isin(filtro_tipo)]
if filtro_formato and 'formato' in df_f.columns:
    df_f = df_f[df_f['formato'].isin(filtro_formato)]
df_f = df_f[(df_f['idx_risco'] >= risco_min) & (df_f['idx_risco'] <= risco_max)]


# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    '<div class="hero-title">📡 TOTVS Intelligence Hub</div>'
    '<div class="hero-sub">Análise semântica de transcrições comerciais · Sprint DataScience</div>',
    unsafe_allow_html=True,
)

if len(df_f) == 0:
    st.warning("Nenhuma reunião corresponde aos filtros aplicados.")
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# ABAS PRINCIPAIS
# ─────────────────────────────────────────────────────────────────────────────
tab_visao, tab_distrib, tab_relat, tab_dicio = st.tabs([
    "📊  Visão Geral",
    "📈  Distribuições & Padrões",
    "📋  Auditoria de Reuniões",
    "🔬  Análise do Dicionário",
])


# ══════════════════════════════════════════════════════════════════════════════
# ABA 1 · VISÃO GERAL
# ══════════════════════════════════════════════════════════════════════════════
with tab_visao:

    # ── KPIs ──────────────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Reuniões", f"{len(df_f):,}")
    k2.metric("Méd. Oportunidade", f"{df_f['idx_oportunidade'].mean():.1f}%",
              delta=f"{df_f['idx_oportunidade'].mean() - df['idx_oportunidade'].mean():.1f}pp vs total",
              delta_color="normal")
    k3.metric("Méd. Risco", f"{df_f['idx_risco'].mean():.1f}%",
              delta=f"{df_f['idx_risco'].mean() - df['idx_risco'].mean():.1f}pp vs total",
              delta_color="inverse")

    nps_media = df_f['nps'].mean() if 'nps' in df_f.columns else None
    k4.metric("NPS Médio", f"{nps_media:.1f}" if nps_media is not None else "—")

    duracao_media = df_f['duracao_min'].mean() if 'duracao_min' in df_f.columns else None
    k5.metric("Duração Média (min)", f"{duracao_media:.0f}" if duracao_media is not None else "—")

    st.divider()

    # ── Linha 1: Scatter + Stacked bar por segmento ───────────────────────────
    col_a, col_b = st.columns([3, 2])

    with col_a:
        st.markdown("**Mapa de Risco vs Oportunidade**")
        cor_col = 'segmento' if 'segmento' in df_f.columns else None
        fig_scatter = px.scatter(
            df_f,
            x='idx_oportunidade',
            y='idx_risco',
            color=cor_col,
            size='total_tokens',
            hover_data=['id_reuniao', 'cliente'] if 'cliente' in df_f.columns else ['id_reuniao'],
            labels={'idx_oportunidade': 'Índice Oportunidade', 'idx_risco': 'Índice Risco'},
            color_discrete_sequence=px.colors.qualitative.Plotly,
        )
        # Quadrantes
        fig_scatter.add_hline(y=50, line_dash="dot", line_color="#30363d")
        fig_scatter.add_vline(x=50, line_dash="dot", line_color="#30363d")
        fig_scatter.add_annotation(x=75, y=75, text="⚡ Urgente", showarrow=False,
                                   font=dict(color='#f85149', size=10))
        fig_scatter.add_annotation(x=75, y=15, text="🚀 Pipeline", showarrow=False,
                                   font=dict(color='#3fb950', size=10))
        fig_scatter.add_annotation(x=15, y=75, text="🔥 Churn", showarrow=False,
                                   font=dict(color='#d29922', size=10))
        fig_scatter.update_layout(**LAYOUT_BASE, height=400,
            xaxis=dict(title='Índice Oportunidade', gridcolor='rgba(128,128,128,.15)', zeroline=False),
            yaxis=dict(title='Índice Risco', gridcolor='rgba(128,128,128,.15)', zeroline=False),
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    with col_b:
        st.markdown("**Distribuição por Segmento**")
        if 'segmento' in df_f.columns:
            df_seg = (df_f.groupby('segmento')
                          .agg(oportunidade=('idx_oportunidade','mean'),
                               risco=('idx_risco','mean'),
                               reunioes=('id_reuniao','count'))
                          .reset_index()
                          .sort_values('oportunidade', ascending=True))
            fig_seg = go.Figure()
            fig_seg.add_bar(y=df_seg['segmento'], x=df_seg['oportunidade'],
                            orientation='h', name='Oportunidade',
                            marker_color=CORES['azul'])
            fig_seg.add_bar(y=df_seg['segmento'], x=-df_seg['risco'],
                            orientation='h', name='Risco',
                            marker_color=CORES['vermelho'])
            fig_seg.update_layout(**LAYOUT_BASE, height=400,
                                  barmode='relative',
                                  xaxis=dict(tickformat='d', zeroline=True,
                                             zerolinecolor='rgba(128,128,128,.3)',
                                             gridcolor='rgba(128,128,128,.1)'),
                                  yaxis=dict(gridcolor='rgba(128,128,128,.1)'),
                                  legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1))
            st.plotly_chart(fig_seg, use_container_width=True)
        else:
            st.info("Coluna 'segmento' não disponível.")

    # ── Linha 2: NPS histogram + Evolução temporal ────────────────────────────
    col_c, col_d = st.columns(2)

    with col_c:
        st.markdown("**Distribuição NPS**")
        if 'nps' in df_f.columns:
            fig_nps = px.histogram(
                df_f, x='nps', nbins=11, color_discrete_sequence=[CORES['azul']],
                labels={'nps': 'Nota NPS'},
            )
            # Zonas NPS
            fig_nps.add_vrect(x0=0, x1=6, fillcolor='rgba(248,81,73,.12)',
                              layer='below', line_width=0, annotation_text="Detratores",
                              annotation_position='top left',
                              annotation_font=dict(color='#f85149', size=10))
            fig_nps.add_vrect(x0=7, x1=8, fillcolor='rgba(210,153,34,.08)',
                              layer='below', line_width=0, annotation_text="Neutros",
                              annotation_position='top left',
                              annotation_font=dict(color='#d29922', size=10))
            fig_nps.add_vrect(x0=9, x1=10, fillcolor='rgba(63,185,80,.08)',
                              layer='below', line_width=0, annotation_text="Promotores",
                              annotation_position='top left',
                              annotation_font=dict(color='#3fb950', size=10))
            fig_nps.update_layout(**LAYOUT_BASE, height=320,
                xaxis=dict(title='Nota NPS', gridcolor='rgba(128,128,128,.1)'),
                yaxis=dict(title='Reuniões', gridcolor='rgba(128,128,128,.1)'),
            )
            st.plotly_chart(fig_nps, use_container_width=True)
        else:
            st.info("NPS não disponível.")

    with col_d:
        st.markdown("**Reuniões por Mês**")
        if 'mes_meeting' in df_f.columns:
            df_mes = (df_f.groupby('mes_meeting')
                          .agg(qtd=('id_reuniao','count'),
                               risco_medio=('idx_risco','mean'))
                          .reset_index()
                          .sort_values('mes_meeting'))
            fig_mes = make_subplots(specs=[[{"secondary_y": True}]])
            fig_mes.add_bar(x=df_mes['mes_meeting'], y=df_mes['qtd'],
                            name='Reuniões', marker_color=CORES['azul'],
                            secondary_y=False)
            fig_mes.add_scatter(x=df_mes['mes_meeting'], y=df_mes['risco_medio'],
                                name='Risco Médio', line_color=CORES['vermelho'],
                                mode='lines+markers', secondary_y=True)
            fig_mes.update_layout(**LAYOUT_BASE, height=320)
            fig_mes.update_yaxes(title_text="Qtd", secondary_y=False, gridcolor='rgba(128,128,128,.12)')
            fig_mes.update_yaxes(title_text="Risco %", secondary_y=True, gridcolor='rgba(128,128,128,.0)')
            st.plotly_chart(fig_mes, use_container_width=True)
        else:
            st.info("Coluna de data não disponível.")

# ══════════════════════════════════════════════════════════════════════════════
# ABA 2 · DISTRIBUIÇÕES & PADRÕES
# ══════════════════════════════════════════════════════════════════════════════
with tab_distrib:

    col_e, col_f = st.columns(2)

    with col_e:
        st.markdown("**Boxplot — Dispersão de Índices**")
        df_box = df_f.melt(
            value_vars=['idx_oportunidade', 'idx_risco'],
            var_name='Métrica', value_name='Valor'
        )
        df_box['Métrica'] = df_box['Métrica'].map({
            'idx_oportunidade': 'Oportunidade',
            'idx_risco':        'Risco',
        })
        fig_box = px.box(
            df_box, x='Métrica', y='Valor', color='Métrica', points='suspectedoutliers',
            color_discrete_map={'Oportunidade': CORES['azul'], 'Risco': CORES['vermelho']},
        )
        fig_box.update_layout(**LAYOUT_BASE, height=400, showlegend=False,
            yaxis=dict(title='Índice (%)', gridcolor='rgba(128,128,128,.15)'),
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with col_f:
        st.markdown("**Histograma — Distribuição de Índices**")
        fig_hist = go.Figure()
        fig_hist.add_histogram(x=df_f['idx_oportunidade'], name='Oportunidade',
                               marker_color=CORES['azul'], opacity=.7, nbinsx=20)
        fig_hist.add_histogram(x=df_f['idx_risco'], name='Risco',
                               marker_color=CORES['vermelho'], opacity=.7, nbinsx=20)
        fig_hist.update_layout(**LAYOUT_BASE, height=400, barmode='overlay',
                               xaxis=dict(title='Índice', gridcolor='rgba(128,128,128,.12)'),
                               yaxis=dict(title='Frequência', gridcolor='rgba(128,128,128,.12)'),
                               legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
                               )
        st.plotly_chart(fig_hist, use_container_width=True)

    st.divider()

    col_g, col_h = st.columns(2)

    with col_g:
        st.markdown("**Frequência Total por Categoria**")
        freq_cols = [c for c in df_f.columns if c.startswith('freq_')]
        df_cat = (df_f[freq_cols].sum()
                                 .reset_index()
                                 .rename(columns={'index':'Categoria', 0:'Total'}))
        df_cat.columns = ['Categoria', 'Total']
        df_cat['Categoria'] = df_cat['Categoria'].str.replace('freq_', '', regex=False)
        df_cat = df_cat.sort_values('Total', ascending=True)
        fig_cat = px.bar(
            df_cat, x='Total', y='Categoria', orientation='h',
            text='Total', color='Total',
            color_continuous_scale=[[0, '#21262d'], [1, CORES['azul']]],
        )
        fig_cat.update_layout(**LAYOUT_BASE, height=380, coloraxis_showscale=False,
            xaxis=dict(title='Total de menções', gridcolor='rgba(128,128,128,.12)'),
        )
        fig_cat.update_traces(textposition='outside')
        st.plotly_chart(fig_cat, use_container_width=True)

    with col_h:
        st.markdown("**Padrões Detectados**")
        padroes_contagem = {}
        for _, row in df_f.iterrows():
            for _, texto_pad in row.get('padroes', []):
                padroes_contagem[texto_pad] = padroes_contagem.get(texto_pad, 0) + 1
        if padroes_contagem:
            df_pad = (pd.DataFrame(padroes_contagem.items(), columns=['Padrão','Ocorrências'])
                        .sort_values('Ocorrências', ascending=True))
            fig_pad = px.bar(df_pad, x='Ocorrências', y='Padrão', orientation='h',
                             color='Ocorrências',
                             color_continuous_scale=[[0,'#21262d'],[.5,CORES['amarelo']],[1,CORES['verde']]],
                             text='Ocorrências')
            fig_pad.update_layout(**LAYOUT_BASE, height=380, coloraxis_showscale=False,
                xaxis=dict(title='Ocorrências', gridcolor='rgba(128,128,128,.12)'),
            )
            fig_pad.update_traces(textposition='outside')
            st.plotly_chart(fig_pad, use_container_width=True)

    # ── Linha extra: Duração vs Risco + Radar por tipo ────────────────────────
    st.divider()
    col_i, col_j = st.columns(2)

    with col_i:
        st.markdown("**Duração da Reunião × Índice de Risco**")
        if 'duracao_min' in df_f.columns:
            fig_dur = px.scatter(
                df_f.dropna(subset=['duracao_min']),
                x='duracao_min', y='idx_risco',
                color='tipo_recurso' if 'tipo_recurso' in df_f.columns else None,
                trendline='ols',
                labels={'duracao_min': 'Duração (min)', 'idx_risco': 'Índice Risco'},
            )
            fig_dur.update_layout(**LAYOUT_BASE, height=380,
                xaxis=dict(title='Duração (min)', gridcolor='rgba(128,128,128,.12)'),
                yaxis=dict(title='Índice Risco', gridcolor='rgba(128,128,128,.12)'),
            )
            st.plotly_chart(fig_dur, use_container_width=True)
        else:
            st.info("Dados de duração não disponíveis.")

    with col_j:
        st.markdown("**Radar — Perfil por Tipo de Recurso**")
        if 'tipo_recurso' in df_f.columns:
            cats_radar = [c.replace('freq_', '') for c in df_f.columns if c.startswith('freq_')]
            fig_radar = go.Figure()
            cores_radar = [CORES['azul'], CORES['verde'], CORES['amarelo'], CORES['roxo']]
            for i, tipo in enumerate(df_f['tipo_recurso'].dropna().unique()):
                sub = df_f[df_f['tipo_recurso'] == tipo]
                valores = [sub[f'freq_{c}'].mean() for c in cats_radar]
                fig_radar.add_trace(go.Scatterpolar(
                    r=valores + [valores[0]],
                    theta=cats_radar + [cats_radar[0]],
                    fill='toself',
                    name=tipo,
                    line_color=cores_radar[i % len(cores_radar)],
                    opacity=.7,
                ))
            fig_radar.update_layout(**LAYOUT_BASE, height=380,
                                    polar=dict(
                                        bgcolor='rgba(0,0,0,0)',
                                        radialaxis=dict(visible=True, color='rgba(128,128,128,.4)', gridcolor='rgba(128,128,128,.2)'),
                                        angularaxis=dict(color='rgba(128,128,128,.7)'),
                                    ),
                                    legend=dict(orientation='h', yanchor='bottom', y=-0.15, xanchor='center', x=0.5),
                                    )
            st.plotly_chart(fig_radar, use_container_width=True)
        else:
            st.info("Coluna 'tipo_recurso' não disponível.")


# ══════════════════════════════════════════════════════════════════════════════
# ABA 3 · AUDITORIA DE REUNIÕES
# ══════════════════════════════════════════════════════════════════════════════
with tab_relat:

    # ── Filtros rápidos de auditoria ──────────────────────────────────────────
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        ordem_por = st.selectbox("Ordenar por", ['idx_risco','idx_oportunidade','nps','duracao_min'])
    with col_f2:
        ordem_asc = st.radio("Direção", ['Decrescente','Crescente'], horizontal=True) == 'Crescente'
    with col_f3:
        max_cards = st.slider("Máximo de cards", 5, 50, 20)

    st.divider()

    df_audit = df_f.sort_values(ordem_por, ascending=ordem_asc, na_position='last').head(max_cards)

    for _, row in df_audit.iterrows():
        nome_cli = row.get('cliente', '—')
        id_reu   = row['id_reuniao']
        segm     = row.get('segmento', '—')
        fmt      = row.get('formato', '—')
        tipo_r   = row.get('tipo_recurso', '—')
        idx_op   = row['idx_oportunidade']
        idx_ri   = row['idx_risco']
        nps_val  = row.get('nps', None)
        dur_val  = row.get('duracao_min', None)
        texto    = row.get('texto', '—')
        padroes  = row.get('padroes', [])
        locutores = row.get('locutores', 0)

        # Badges de padrão
        badges = ' '.join(badge_html(tipo, txt) for tipo, txt in padroes)

        with st.container():
            st.markdown(f"""
<div class="meeting-card">
  <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:1rem;">
    <div>
      <div style="font-weight:700;font-size:1rem;color:#e6edf3;">
        🏢 {nome_cli} &nbsp;<span style="color:#8b949e;font-size:.85rem;font-weight:400;">ID {id_reu}</span>
      </div>
      <div style="color:#8b949e;font-size:.8rem;margin:.25rem 0 .5rem;">
        {segm} · {fmt} · {tipo_r} · {locutores} locutores · {f'{dur_val:.0f} min' if dur_val else '—'}
      </div>
      <div>{badges}</div>
    </div>
    <div style="text-align:right;white-space:nowrap;flex-shrink:0;">
      <div style="font-family:'JetBrains Mono',monospace;color:{cor_idx(idx_op)};font-size:1.3rem;font-weight:700;">{idx_op}%</div>
      <div style="color:#8b949e;font-size:.7rem;text-transform:uppercase;">Oportunidade</div>
      <div style="font-family:'JetBrains Mono',monospace;color:{cor_idx(idx_ri, invertido=True)};font-size:1.3rem;font-weight:700;margin-top:.5rem;">{idx_ri}%</div>
      <div style="color:#8b949e;font-size:.7rem;text-transform:uppercase;">Risco</div>
      {f'<div style="color:#d29922;font-size:.85rem;margin-top:.5rem;">NPS {int(nps_val)}</div>' if nps_val is not None and not (isinstance(nps_val, float) and pd.isna(nps_val)) else ''}
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

            # Detalhes em expander (fora do HTML para funcionar corretamente)
            with st.expander("Ver transcricao e termos detectados"):
                # Termos detectados
                hit_cols = [c for c in row.index if c.startswith('hits_')]
                qualquer_hit = any(str(row.get(c, '')).strip() for c in hit_cols)
                if qualquer_hit:
                    cols_hit = st.columns(len(hit_cols))
                    for ci, hc in enumerate(hit_cols):
                        cat_nome = hc.replace('hits_', '')
                        termos_det = str(row.get(hc, '')).strip()
                        with cols_hit[ci]:
                            st.caption(f"**{cat_nome}**")
                            if termos_det:
                                for t_det in termos_det.split(', '):
                                    st.code(t_det, language=None)
                            else:
                                st.caption("---")
                    st.divider()

                # Busca por palavra na transcricao
                busca = st.text_input(
                    "Buscar palavra ou trecho",
                    placeholder="ex: cancelar, protheus, modulo...",
                    key=f"busca_{id_reu}"
                )

                texto_exibir = str(texto)

                if busca.strip():
                    termo_busca = busca.strip()
                    padrao_busca = re.compile(re.escape(termo_busca), re.IGNORECASE)
                    ocorrencias = list(padrao_busca.finditer(texto_exibir))

                    if ocorrencias:
                        n_occ = len(ocorrencias)
                        st.success(f"{n_occ} ocorrencia(s) de '{termo_busca}' encontrada(s)")
                        for i, m in enumerate(ocorrencias[:10], 1):
                            inicio = max(0, m.start() - 60)
                            fim = min(len(texto_exibir), m.end() + 60)
                            trecho = texto_exibir[inicio:fim].replace("\n", " ")
                            trecho_dest = padrao_busca.sub(
                                lambda x: f"**:orange[{x.group()}]**", trecho
                            )
                            st.markdown(f"`#{i}` ...{trecho_dest}...")
                        if n_occ > 10:
                            st.caption(f"+ {n_occ - 10} ocorrencias adicionais nao exibidas.")
                    else:
                        st.warning(f"Nenhuma ocorrencia de '{termo_busca}' nesta transcricao.")

                st.text_area("Transcricao completa", value=texto_exibir, height=260,
                             disabled=True, key=f"txt_{id_reu}")

    # ── Tabela exportável ─────────────────────────────────────────────────────
    st.divider()
    st.markdown("**Tabela resumida (todas as reuniões filtradas)**")
    export_cols = ['id_reuniao', 'cliente', 'segmento', 'tipo_recurso',
                   'idx_oportunidade', 'idx_risco', 'nps', 'duracao_min']
    export_cols = [c for c in export_cols if c in df_f.columns]
    st.dataframe(
        df_f[export_cols].sort_values('idx_risco', ascending=False),
        use_container_width=True,
        height=300,
    )


# ══════════════════════════════════════════════════════════════════════════════
# ABA 4 · ANÁLISE DO DICIONÁRIO
# ══════════════════════════════════════════════════════════════════════════════
with tab_dicio:
    st.markdown(
        "### Cobertura e Efetividade do Dicionário"
        '<span class="sim-badge" data-tip="Versão simulada — integração direta com protótipo Java em desenvolvimento">i</span>',
        unsafe_allow_html=True,
    )
    st.markdown(
        "Avalia quais termos do dicionário realmente aparecem nas transcrições "
        "e quais têm maior poder de sinalização."
    )

    # ── Cobertura por categoria ───────────────────────────────────────────────
    cobertura = []
    for cat, termos in dicionario.items():
        if not termos:
            continue
        textos_all = ' '.join(df_f.get('texto', pd.Series(dtype=str)).fillna('').str.lower())
        for t in termos:
            ocorr = len(re.findall(r'\b' + re.escape(t.lower()) + r'\b', textos_all))
            cobertura.append({'Categoria': cat, 'Termo': t, 'Ocorrências': ocorr})

    df_cob = pd.DataFrame(cobertura).sort_values(['Categoria','Ocorrências'], ascending=[True, False])

    col_k, col_l = st.columns(2)

    with col_k:
        st.markdown("**Termos com maior ocorrência**")
        top20 = df_cob.nlargest(20, 'Ocorrências')
        fig_top = px.bar(
            top20, x='Ocorrências', y='Termo', color='Categoria',
            orientation='h', text='Ocorrências',
        )
        fig_top.update_layout(**LAYOUT_BASE, height=500,
            xaxis=dict(title='Ocorrências', gridcolor='rgba(128,128,128,.12)'),
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        )
        fig_top.update_traces(textposition='outside')
        st.plotly_chart(fig_top, use_container_width=True)

    with col_l:
        st.markdown("**Termos sem ocorrência (candidatos a revisão)**")
        sem_ocorr = df_cob[df_cob['Ocorrências'] == 0]
        if not sem_ocorr.empty:
            st.dataframe(sem_ocorr[['Categoria','Termo']], use_container_width=True, height=420)
        else:
            st.success("Todos os termos do dicionário têm ao menos 1 ocorrência.")

    st.divider()

    # ── TF-IDF completa ───────────────────────────────────────────────────────
    st.markdown("**Termos Emergentes (TF-IDF) — candidatos a inclusão no dicionário**")
    if not termos_tfidf.empty:
        fig_tfidf = px.bar(
            termos_tfidf.sort_values('score_tfidf'),
            x='score_tfidf', y='termo', orientation='h',
            text=termos_tfidf.sort_values('score_tfidf')['score_tfidf'].round(1),
            color='score_tfidf',
            color_continuous_scale=[[0,'#21262d'],[1, CORES['roxo']]],
        )
        fig_tfidf.update_layout(**LAYOUT_BASE, height=440, coloraxis_showscale=False,
            xaxis=dict(title='Score TF-IDF', gridcolor='rgba(128,128,128,.12)'),
        )
        fig_tfidf.update_traces(textposition='outside')
        st.plotly_chart(fig_tfidf, use_container_width=True)
    else:
        st.info("Nenhum termo emergente identificado.")

    st.divider()

    # ── Correlação frequência × risco ─────────────────────────────────────────
    st.markdown("**Correlação: Frequência de Categoria × Índice de Risco**")
    freq_cols_disp = [c for c in df_f.columns if c.startswith('freq_')]
    if freq_cols_disp:
        corr_data = []
        for fc in freq_cols_disp:
            cat_nome = fc.replace('freq_', '')
            corr_op = df_f[fc].corr(df_f['idx_oportunidade'])
            corr_ri = df_f[fc].corr(df_f['idx_risco'])
            corr_data.append({'Categoria': cat_nome,
                              'Corr. c/ Oportunidade': round(corr_op, 3),
                              'Corr. c/ Risco':        round(corr_ri, 3)})
        df_corr = pd.DataFrame(corr_data)
        fig_corr = go.Figure()
        fig_corr.add_bar(name='Corr. c/ Oportunidade',
                         x=df_corr['Categoria'], y=df_corr['Corr. c/ Oportunidade'],
                         marker_color=CORES['azul'])
        fig_corr.add_bar(name='Corr. c/ Risco',
                         x=df_corr['Categoria'], y=df_corr['Corr. c/ Risco'],
                         marker_color=CORES['vermelho'])
        fig_corr.update_layout(**LAYOUT_BASE, height=380, barmode='group',
                               yaxis=dict(zeroline=True, zerolinecolor='rgba(128,128,128,.3)',
                                          gridcolor='rgba(128,128,128,.12)', title='Correlação de Pearson'),
                               legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
                               )
        st.plotly_chart(fig_corr, use_container_width=True)


# Projeto ECAC 2026/2027 — Reconhecimento de Emoções em Música (MERGE-ECAC)

**Grupo:**
- Daniel Ribeiro — 2023208712
- Matilde Ângelo — 2023210357
- José Nuno — 2023209473

## Conteúdo da Entrega

- `relatorio_ecac.pdf` — Relatório final (12 páginas, respondendo às questões 2.1–16.5, incluindo a Grelha Obrigatória da Secção 12, a Tabela 14.1 e a Tabela de Paridade 16.3).
- `relatorio_ecac.docx` — Versão editável (Word / Google Docs) equivalente ao relatório PDF.
- `leitura.py` — Código completo e reproduzível (`SEED = 42`) de todas as Secções 1–16.
- `requirements.txt` — Dependências Python para executar `leitura.py`.
- `base_app/` — Aplicação Streamlit integrada com a pipeline final (`student_pipeline.py`, `contract.py`, `app.py`, `model.joblib`, `ecac_extractors/`, `requirements.txt`, `README.md`).
- `outputs/` — Tabelas (`.csv`), sumários (`.json`) e figuras (`.png`) produzidos por `leitura.py` e citados no relatório.
- `response.txt` — Registo textual detalhado das respostas 2.1–16.5.

## Estrutura de Pastas Esperada (Dataset)

Coloque a pasta `dataset/` fornecida pela disciplina ao lado de `leitura.py` e `base_app/` (ambos os layouts são detetados automaticamente):
- Layout oficial: `dataset/build/MERGE_ECAC/...` e `dataset/dataset/{audio,lyrics,album_covers}/Q1..Q4/`
- Layout alternativo: `build/MERGE_ECAC/...` e `dataset/{audio,lyrics,album_covers}/Q1..Q4/`

## 1. Reproduzir a Experiência Completa (`leitura.py`)

Python 3.12+ recomendado:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python leitura.py
```

*(Opcional, sem acesso à internet: definir a variável de ambiente `ECAC_MODELS_DIR` com a pasta local dos pesos de `ecac_extractors`.)*

## 2. Executar a Aplicação Integrada (`base_app/`)

```bash
cd base_app
pip install -r requirements.txt
streamlit run app.py
```

Para voltar a ajustar e gravar `base_app/model.joblib` a partir das músicas de treino (excluindo `test_songs.csv`, `truth/`, `merge_original/` e `av_values.csv`):

```bash
cd base_app
python student_pipeline.py
```

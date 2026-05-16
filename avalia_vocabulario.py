#!/usr/bin/env python3
"""
Gera gabarito (EN→PT via Google Translate) e avalia o Significado linha a linha.

Critério (automático, com limitações):
- Pontuação = máximo entre:
  (1) proximidade (rapidfuzz) resposta vs. gabarito EN→PT;
  (2) proximidade inglês original vs. PT→EN da resposta (capta sinónimos como
      \"bravo\"→angry, \"muito e bastante\"→a lot of);
  (3) similaridade semântica multilingue (sentence-transformers), 0–100.
- Linhas com coluna 2 vazias: \"Em branco\".
- Limiar padrão 72/100: abaixo = \"Erro\" (possíveis falsos positivos/negativos;
  siglas e glossários longos podem precisar revisão humana).
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import openpyxl
import torch
from deep_translator import GoogleTranslator
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer, util

INPUT_XLSX = Path(__file__).resolve().parent / "Vocabulario_Ingles.xlsx"
OUTPUT_XLSX = Path(__file__).resolve().parent / "Vocabulario_Ingles_avaliado.xlsx"
CHUNK = 200
THRESHOLD = 72.0
SLEEP_BETWEEN_CHUNKS = 1.0


def is_blank(v) -> bool:
    if v is None:
        return True
    if isinstance(v, str) and v.strip() == "":
        return True
    return False


def norm(s: str) -> str:
    s = str(s).lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s


def score_user_vs_ref(user: str, ref: str) -> float:
    u, r = norm(user), norm(ref)
    if not u or not r:
        return 0.0
    u_parts = re.split(r"[,;/]|\s+e\s+", u)
    u_parts = [p.strip() for p in u_parts if p.strip()]
    scores: list[float] = []
    scores.append(float(fuzz.token_set_ratio(u, r)))
    scores.append(float(fuzz.partial_ratio(u, r)))
    for p in u_parts:
        scores.append(float(fuzz.token_set_ratio(p, r)))
        scores.append(float(fuzz.partial_ratio(p, r)))
    return max(scores)


def score_en_vs_backtrans(en: str, back_en: str) -> float:
    a, b = norm(en), norm(back_en)
    if not a or not b:
        return 0.0
    return max(
        float(fuzz.token_set_ratio(a, b)),
        float(fuzz.partial_ratio(a, b)),
    )


def translate_batch_retry(translator: GoogleTranslator, texts: list[str]) -> list[str]:
    delays = [2, 5, 10, 20]
    last: Exception | None = None
    for attempt, delay in enumerate([0] + delays):
        try:
            if delay:
                time.sleep(delay)
            return translator.translate_batch(texts)
        except Exception as e:  # noqa: BLE001
            last = e
            if attempt == len(delays):
                break
    assert last is not None
    raise last


def main() -> None:
    wb = openpyxl.load_workbook(INPUT_XLSX, data_only=True)
    ws = wb.active

    rows_data: list[tuple[str, str | None, str | None]] = []
    for r in range(2, ws.max_row + 1):
        c1 = ws.cell(r, 1).value
        c2 = ws.cell(r, 2).value
        c3 = ws.cell(r, 3).value
        rows_data.append(
            (str(c1).strip() if c1 is not None else "", c2, c3)
        )

    english = [c1 for c1, _, _ in rows_data]
    tr_en_pt = GoogleTranslator(source="en", target="pt")
    tr_pt_en = GoogleTranslator(source="pt", target="en")

    refs: list[str] = []
    for i in range(0, len(english), CHUNK):
        chunk = english[i : i + CHUNK]
        print(f"EN→PT {i + 1}–{i + len(chunk)} / {len(english)} …")
        out = translate_batch_retry(tr_en_pt, chunk)
        if len(out) != len(chunk):
            raise RuntimeError(f"Tamanho inesperado: {len(out)} != {len(chunk)}")
        refs.extend(out)
        time.sleep(SLEEP_BETWEEN_CHUNKS)

    filled_idx: list[int] = []
    filled_en: list[str] = []
    filled_user: list[str] = []
    for i, (en, u, _) in enumerate(rows_data):
        if is_blank(u):
            continue
        filled_idx.append(i)
        filled_en.append(en)
        filled_user.append(str(u).strip())

    backs_primary: list[str] = []
    for i in range(0, len(filled_user), CHUNK):
        chunk = filled_user[i : i + CHUNK]
        print(f"PT→EN (resposta) {i + 1}–{i + len(chunk)} / {len(filled_user)} …")
        backs_primary.extend(translate_batch_retry(tr_pt_en, chunk))
        time.sleep(SLEEP_BETWEEN_CHUNKS)

    # Segunda leva: vírgulas → \" e \" (melhora \"muito, bastante\" etc.)
    variant_users: list[str] = []
    variant_map: list[int] = []  # índice em filled_*
    for j, u in enumerate(filled_user):
        if "," not in u:
            continue
        variant_users.append(re.sub(r"\s*,\s*", " e ", u))
        variant_map.append(j)

    backs_variant: list[str] = [""] * len(variant_users)
    if variant_users:
        for i in range(0, len(variant_users), CHUNK):
            chunk = variant_users[i : i + CHUNK]
            print(f"PT→EN (variante vírgulas) {i + 1}–{i + len(chunk)} / {len(variant_users)} …")
            part = translate_batch_retry(tr_pt_en, chunk)
            for k, b in enumerate(part):
                backs_variant[i + k] = b
            time.sleep(SLEEP_BETWEEN_CHUNKS)

    print("A carregar modelo de similaridade semântica …")
    st_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    st_model.to(device)

    emb_en = st_model.encode(
        filled_en,
        convert_to_tensor=True,
        device=device,
        show_progress_bar=True,
        batch_size=64,
    )
    emb_pt = st_model.encode(
        filled_user,
        convert_to_tensor=True,
        device=device,
        show_progress_bar=True,
        batch_size=64,
    )
    sem_scores = torch.diagonal(util.cos_sim(emb_en, emb_pt)).clamp(0, 1) * 100.0
    sem_list = [float(x) for x in sem_scores.cpu().tolist()]

    scores_filled: list[float] = []
    for j in range(len(filled_user)):
        en = filled_en[j]
        u = filled_user[j]
        ref = refs[filled_idx[j]]
        s_fuzz = score_user_vs_ref(u, ref)
        s_back = score_en_vs_backtrans(en, backs_primary[j])
        s_sem = sem_list[j]
        s = max(s_fuzz, s_back, s_sem)
        scores_filled.append(s)

    for k, j in enumerate(variant_map):
        s_v = score_en_vs_backtrans(filled_en[j], backs_variant[k])
        if s_v > scores_filled[j]:
            scores_filled[j] = s_v

    out_wb = openpyxl.Workbook()
    out_ws = out_wb.active
    assert out_ws is not None
    out_ws.title = ws.title or "Vocabulário"

    base_cols = ["Conteúdo", "Significado (resposta)", "Prioridade"]
    extra = ["Gabarito (EN→PT automático)", "Pontuação (0–100)", "Avaliação"]
    for c, h in enumerate(base_cols, start=1):
        out_ws.cell(1, c, h)
    for c, h in enumerate(extra, start=len(base_cols) + 1):
        out_ws.cell(1, c, h)

    total_linhas = len(rows_data)
    preenchidos = 0
    brancos = 0
    acertos = 0
    erros = 0

    j_fill = 0
    for idx, ((c1, c2, c3), ref) in enumerate(zip(rows_data, refs, strict=True), start=2):
        out_ws.cell(idx, 1, c1)
        out_ws.cell(idx, 2, c2 if not is_blank(c2) else None)
        out_ws.cell(idx, 3, c3)
        out_ws.cell(idx, 4, ref)

        if is_blank(c2):
            brancos += 1
            out_ws.cell(idx, 5, None)
            out_ws.cell(idx, 6, "Em branco")
            continue

        preenchidos += 1
        sc = scores_filled[j_fill]
        j_fill += 1
        out_ws.cell(idx, 5, round(sc, 1))
        if sc >= THRESHOLD:
            acertos += 1
            out_ws.cell(idx, 6, "Acerto")
        else:
            erros += 1
            out_ws.cell(idx, 6, "Erro")

    out_wb.save(OUTPUT_XLSX)

    print()
    print("=== Resumo ===")
    print(f"Total de linhas (palavras/frases): {total_linhas}")
    print(f"Coluna 2 preenchida: {preenchidos}")
    print(f"Coluna 2 em branco: {brancos}")
    print(f"Acertos (pontuação ≥ {THRESHOLD:g}): {acertos}")
    print(f"Erros (preenchido e pontuação < {THRESHOLD:g}): {erros}")
    print(f"Ficheiro gerado: {OUTPUT_XLSX}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Revisão manual das linhas marcadas como erro pelo critério automático.

Atualiza as colunas «Está Certo?» e «Gabarito» nas linhas acordadas e
imprime métricas e contagens morfossintéticas (spaCy) para linhas com Sim.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment
import spacy

XLSX = Path(__file__).resolve().parent / "Vocabulario_Ingles.xlsx"

# Linhas (número da folha Excel) onde a resposta foi revista e aceite.
MANUAL_ACERTO: frozenset[int] = frozenset(
    {
        6,  # A.M.
        12,  # across
        65,  # as ... as
        162,  # call
        193,  # check-in
        212,  # clear
        274,  # cup
        315,  # dish
        323,  # download
        325,  # doze off
        393,  # eyelash (cílios, com ortografia a corrigir)
        419,  # fight
        423,  # find
        424,  # fine
        476,  # get
        507,  # goodbye
        519,  # groceries
        630,  # it
        632,  # its
        646,  # junk food
        788,  # near
        804,  # nice
        841,  # on
        856,  # order
        870,  # P.M.
        912,  # pick
        1029,  # room
        1074,  # set
        1079,  # several
        1215,  # sweater
        1268,  # thin
        1299,  # too
        1331,  # ugly
        1336,  # under
        1373,  # wake up
        1421,  # will
    }
)

METODO = (
    "Método (réplica do processo automático): a pontuação original é o máximo entre "
    "(1) proximidade da resposta ao gabarito Google EN→PT (rapidfuzz), "
    "(2) alinhamento do inglês original com a retrotradução PT→EN da resposta "
    "(incluindo variante em que vírgulas são trocadas por « e »), "
    "e (3) similaridade semântica multilingue (sentence-transformers, "
    "paraphrase-multilingual-MiniLM-L12-v2). Com resposta preenchida, "
    "«Está Certo?» = Sim quando essa pontuação é ≥ 72 ou após revisão manual."
)


def parse_gabarito_cell(text: str) -> tuple[str, str, str]:
    ref = ""
    score = ""
    cls = ""
    m = re.search(
        r"Tradução de referência automática \(EN→PT\):\s*(.+)",
        text,
    )
    if m:
        ref = m.group(1).split("\n", 1)[0].strip()
    m = re.search(r"Pontuação combinada \(0–100\):\s*([^\n]+)", text)
    if m:
        score = m.group(1).strip()
    m = re.search(r"Classificação automática:\s*([^\n]+)", text)
    if m:
        cls = m.group(1).strip()
    return ref, score, cls


def build_gabarito_manual_ok(ref: str, score: str, cls_inicial: str) -> str:
    return (
        f"Tradução de referência automática (EN→PT): {ref}\n"
        f"Pontuação automática combinada (0–100): {score}\n"
        f"Classificação automática inicial: {cls_inicial}\n"
        "Revisão manual: resposta aceite como correta ou plausível em contexto "
        "pedagógico → passa a contar como acerto.\n"
        "Classificação final: Acerto (revisão manual)\n"
        f"{METODO}"
    )


def build_gabarito_branco(ref: str) -> str:
    return (
        f"Tradução de referência automática (EN→PT): {ref}\n"
        "Pontuação combinada (0–100): — (sem resposta na coluna Significado)\n"
        "Classificação automática: Em branco (célula de tradução vazia)\n"
        f"{METODO}"
    )


def map_pos(pos: str) -> str:
    return {
        "NOUN": "substantivo",
        "PROPN": "nome próprio",
        "VERB": "verbo",
        "AUX": "verbo auxiliar",
        "ADJ": "adjetivo",
        "ADV": "advérbio",
        "DET": "artigo / determinante",
        "ADP": "preposição",
        "PRON": "pronome",
        "CCONJ": "conjunção",
        "SCONJ": "conjunção",
        "PART": "partícula",
        "INTJ": "interjeição",
        "NUM": "numeral",
        "PUNCT": "outro",
        "SYM": "outro",
        "X": "outro",
        "SPACE": "outro",
    }.get(pos, "outro / não classificado")


def classify_entry(nlp: spacy.language.Language, text: str) -> str:
    t = str(text).strip()
    if not t:
        return "outro / não classificado"
    doc = nlp(t)
    tokens = [x for x in doc if not x.is_space and not x.is_punct]
    if not tokens:
        return "outro / não classificado"
    if len(tokens) == 1:
        return map_pos(tokens[0].pos_)
    roots = [x for x in tokens if x.dep_ == "ROOT"]
    if roots:
        return map_pos(roots[0].pos_)
    return map_pos(tokens[0].pos_)


def main() -> None:
    wb = openpyxl.load_workbook(XLSX)
    ws = wb.active
    wrap = Alignment(wrap_text=True, vertical="top")

    for r in sorted(MANUAL_ACERTO):
        g_old = ws.cell(r, 5).value or ""
        ref, score, cls_ini = parse_gabarito_cell(g_old)
        if not ref:
            ref = "(n/d)"
        ws.cell(r, 4, "Sim")
        ws.cell(r, 5, build_gabarito_manual_ok(ref, score, cls_ini or "Erro"))
        ws.cell(r, 5).alignment = wrap

    wb.save(XLSX)

    wb2 = openpyxl.load_workbook(XLSX, data_only=True)
    ws2 = wb2.active

    total = ws2.max_row - 1
    preenchidos = brancos = acertos = erros = 0
    erros_detalhe: list[tuple[int, str, str, str]] = []

    for r in range(2, ws2.max_row + 1):
        en = ws2.cell(r, 1).value
        pt = ws2.cell(r, 2).value
        ok = ws2.cell(r, 4).value
        gab = ws2.cell(r, 5).value or ""

        pt_blank = pt is None or (isinstance(pt, str) and not pt.strip())
        if pt_blank:
            brancos += 1
        else:
            preenchidos += 1
            if ok == "Sim":
                acertos += 1
            else:
                erros += 1
                ref, _, _ = parse_gabarito_cell(gab)
                erros_detalhe.append(
                    (r, str(en), str(pt).strip(), ref[:120] + ("…" if len(ref) > 120 else ""))
                )

    assert total == preenchidos + brancos
    assert preenchidos == acertos + erros

    print("=== Métricas (após revisão manual) ===")
    print(f"Total de linhas: {total}")
    print(f"Coluna 2 preenchida: {preenchidos}")
    print(f"Coluna 2 em branco: {brancos}")
    print(f"Acertos (Sim): {acertos}")
    print(f"Erros (Não, com resposta): {erros}")

    nlp = spacy.load("en_core_web_sm")
    pos_counts: Counter[str] = Counter()
    for r in range(2, ws2.max_row + 1):
        if ws2.cell(r, 4).value != "Sim":
            continue
        en = ws2.cell(r, 1).value
        cat = classify_entry(nlp, str(en))
        pos_counts[cat] += 1

    print("\n=== Itens com «Sim» por classe (inglês, 1 rótulo por linha) ===")
    for k, v in sorted(pos_counts.items(), key=lambda x: (-x[1], x[0])):
        print(f"{k}: {v}")

    print("\n=== Erros restantes (Não + coluna 2 preenchida) ===")
    for row in erros_detalhe:
        print(row[0], "|", row[1], "|", row[2], "| ref:", row[3])


if __name__ == "__main__":
    main()

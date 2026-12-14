# Python 3.11 | Exportación profesional del expediente histórico (XLSX / PDF)
"""Genera reportes descargables en `artifacts/exports/` con openpyxl y reportlab."""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config.settings import ARTIFACTS_DIR

EXPORT_DIR = ARTIFACTS_DIR / "exports"
ENCABEZADO = "AgroMüröntö IA · Fundación Müröntö"


def _nombre_base(expediente: Mapping[str, Any], extension: str) -> str:
    contexto = expediente.get("contexto", {})
    texto = str(
        expediente.get("estado")
        or contexto.get("municipio")
        or contexto.get("estado")
        or "expediente"
    )
    safe = "".join(c if c.isalnum() else "_" for c in texto).strip("_")[:40]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    short = hashlib.md5(f"{safe}:{stamp}".encode("utf-8")).hexdigest()[:5]
    return f"{safe}_{stamp}_{short}.{extension}"


def _resumen(expediente: Mapping[str, Any]) -> Dict[str, Any]:
    ctx = expediente.get("contexto", {})
    ia = expediente.get("aptitud_ia", {})
    fao = expediente.get("aptitud_fao", {})
    fisico = fao.get("caracterizacion_fisica_suelo_hidrico", {})
    suelo = fisico.get("suelo", {})
    zona_fao = fao.get("zonificacion_aptitud_fao", {})
    rend = fao.get("rendimiento_estimado", {})
    lab = expediente.get("labranza", {})
    return {
        "titulo": str(expediente.get("estado") or ctx.get("municipio") or "Zona evaluada"),
        "estado": str(ctx.get("estado") or expediente.get("estado", "")),
        "municipio": str(ctx.get("municipio", "")),
        "fecha_corte": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "cultivo": str(zona_fao.get("cultivo_nombre", ctx.get("cultivo", "auto"))),
        "textura_usda": str(suelo.get("textura_usda", "")),
        "taxonomia_wrb": str(fisico.get("taxonomia_wrb", "")),
        "arena_pct": suelo.get("arena_pct", 0.0),
        "limo_pct": suelo.get("limo_pct", 0.0),
        "arcilla_pct": suelo.get("arcilla_pct", 0.0),
        "drenaje": str(fisico.get("drenaje", "")),
        "ph": suelo.get("ph", 0.0),
        "soc_g_kg": suelo.get("soc_g_kg", 0.0),
        "ifa_final": ia.get("ifa_score", expediente.get("ifa_medio", 0.0)),
        "clase_fao": str(zona_fao.get("clase_global_fao", "")),
        "rendimiento_kg_ha": rend.get("rendimiento_estimado_kg_ha", 0.0),
        "estado_labranza": str(lab.get("estado_actual", {}).get("clase", "")),
        "pronostico_labranza": str(lab.get("pronostico_30d", {}).get("clase", "")),
        "fuentes": ", ".join(fisico.get("fuentes_verificadas", [])) or str(fisico.get("origen_datos", "")),
    }


def _serie(expediente: Mapping[str, Any]) -> List[Dict[str, Any]]:
    historial = expediente.get("historial_zona", {})
    clima = expediente.get("clima", {})
    fechas = list(historial.get("fechas", []))
    oni = list(expediente.get("oni_historico", []))
    eventos = list(expediente.get("eventos_climaticos", []))
    filas: List[Dict[str, Any]] = []
    for i, fecha in enumerate(fechas):
        filas.append({
            "fecha": fecha,
            "ndvi": historial.get("ndvi", [0.0] * len(fechas))[i] if i < len(historial.get("ndvi", [])) else 0.0,
            "evi": historial.get("evi", [0.0] * len(fechas))[i] if i < len(historial.get("evi", [])) else 0.0,
            "ndwi": historial.get("ndwi", [0.0] * len(fechas))[i] if i < len(historial.get("ndwi", [])) else 0.0,
            "ndti": historial.get("ndti", [0.0] * len(fechas))[i] if i < len(historial.get("ndti", [])) else 0.0,
            "bsi": historial.get("bsi", [0.0] * len(fechas))[i] if i < len(historial.get("bsi", [])) else 0.0,
            "precip_mm": historial.get("precipitacion_mm", [0.0] * len(fechas))[i] if i < len(historial.get("precipitacion_mm", [])) else 0.0,
            "oni": oni[i] if i < len(oni) else 0.0,
            "ifa_historico": historial.get("ifa_estimado", [0.0] * len(fechas))[i] if i < len(historial.get("ifa_estimado", [])) else 0.0,
            "labranza": "Labrado" if historial.get("labrado_historico", [False] * len(fechas))[i] else "No labrado",
            "eventos": eventos[i] if i < len(eventos) else "",
            "fuente": clima.get("origen", "fallback_calibrado"),
        })
    return filas


def _desglose(expediente: Mapping[str, Any]) -> List[Dict[str, Any]]:
    pix = expediente.get("clasificacion_pixel", {})
    if pix.get("desglose_cultivos_parcela"):
        return list(pix["desglose_cultivos_parcela"])
    return list(expediente.get("desglose_zonas", []) or [])


def exportar_historial_excel(expediente: Mapping[str, Any], nombre: Optional[str] = None) -> str:
    """Escribe un XLSX con resumen, serie 2020-hoy y desglose de cultivos."""
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = EXPORT_DIR / (nombre or _nombre_base(expediente, "xlsx"))
    res = _resumen(expediente)
    wb = Workbook()

    ws = wb.active
    ws.title = "Resumen_Ejecutivo"
    ws.append(["AgroMüröntö IA · Expediente agronómico"])
    ws["A1"].font = Font(size=15, bold=True, color="FFFFFF")
    ws["A1"].fill = PatternFill("solid", fgColor="0F172A")
    ws.append([])
    for k, v in res.items():
        ws.append([k.replace("_", " ").title(), v])
    ws.append([])
    ws.append(["Nota", "Datos observacionales sujetos a verificación de fuente; fallback calibrado cuando no hay evidencia real."])
    for col in (1, 2):
        ws.column_dimensions[get_column_letter(col)].width = 38 if col == 1 else 60
    for row in ws.iter_rows(min_row=3, max_row=ws.max_row):
        row[0].font = Font(bold=True, color="1E3A8A")

    ws2 = wb.create_sheet("Serie_Historica_2020_Actual")
    columnas = [
        "fecha", "ndvi", "evi", "ndwi", "ndti", "bsi", "precip_mm",
        "oni", "ifa_historico", "labranza", "eventos", "fuente",
    ]
    ws2.append([c.replace("_", " ").title() for c in columnas])
    for cell in ws2[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="0284C7")
        cell.alignment = Alignment(horizontal="center")
    for fila in _serie(expediente):
        ws2.append([fila.get(c, "") for c in columnas])
    ws2.freeze_panes = "A2"
    for i, col in enumerate(columnas, start=1):
        ws2.column_dimensions[get_column_letter(i)].width = max(14, len(col) + 3)

    ws3 = wb.create_sheet("Desglose_Cultivos_Pixeles")
    desglose = _desglose(expediente)
    if desglose:
        claves = list(desglose[0].keys())
        ws3.append([c.replace("_", " ").title() for c in claves])
        for cell in ws3[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="0D9488")
        for item in desglose:
            ws3.append([item.get(c, "") for c in claves])
        for i, col in enumerate(claves, start=1):
            ws3.column_dimensions[get_column_letter(i)].width = max(16, len(col) + 3)
    else:
        ws3.append(["Sin desglose disponible"])

    wb.save(path)
    return str(path)


def exportar_historial_pdf(expediente: Mapping[str, Any], nombre: Optional[str] = None) -> str:
    """Escribe un PDF técnico paginado con KPIs, suelo, labranza e histórico."""
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = EXPORT_DIR / (nombre or _nombre_base(expediente, "pdf"))
    doc = SimpleDocTemplate(
        str(path), pagesize=landscape(A4),
        leftMargin=28, rightMargin=28, topMargin=26, bottomMargin=26,
        title="AgroMüröntö IA - Expediente histórico",
    )
    styles = getSampleStyleSheet()
    titulo = ParagraphStyle(
        "titulo", parent=styles["Title"], fontSize=17, textColor=colors.HexColor("#0F172A"),
        alignment=TA_CENTER, spaceAfter=8,
    )
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#0369A1"))
    normal = ParagraphStyle("normal", parent=styles["BodyText"], fontSize=8.5, leading=11)
    res = _resumen(expediente)
    story = [
        Paragraph(ENCABEZADO, titulo),
        Paragraph(f"<b>Expediente:</b> {res['titulo']} · <b>Corte:</b> {res['fecha_corte']}", normal),
        Spacer(1, 8),
        Paragraph("1. Indicadores agronómicos", h2),
    ]

    kpis = [
        ["IFA final", f"{float(res['ifa_final']):.4f}"],
        ["Clase FAO", res["clase_fao"]],
        ["Cultivo", res["cultivo"]],
        ["Rendimiento estimado", f"{float(res['rendimiento_kg_ha']):,.0f} kg/ha"],
    ]
    t = Table(kpis, colWidths=[150, 200, 150, 220])
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ]))
    story += [t, Spacer(1, 10), Paragraph("2. Perfil edáfico y tipo de suelo", h2)]

    suelo = [
        ["Textura USDA", res["textura_usda"], "Taxonomía WRB/FAO", res["taxonomia_wrb"]],
        ["Arena %", f"{float(res['arena_pct']):.1f}", "Limo %", f"{float(res['limo_pct']):.1f}"],
        ["Arcilla %", f"{float(res['arcilla_pct']):.1f}", "Drenaje", res["drenaje"]],
        ["pH", f"{float(res['ph']):.2f}", "SOC g/kg", f"{float(res['soc_g_kg']):.1f}"],
    ]
    t2 = Table(suelo, colWidths=[120, 200, 150, 250])
    t2.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E2E8F0")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#E2E8F0")),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
    ]))
    story += [t2, Spacer(1, 10), Paragraph("3. Labranza", h2)]
    story.append(Paragraph(f"Estado actual: <b>{res['estado_labranza']}</b><br/>Pronóstico 30 días: <b>{res['pronostico_labranza']}</b>", normal))
    story += [Spacer(1, 10), Paragraph("4. Distribución de cultivos detectados por píxel (10 m)", h2)]

    desglose = _desglose(expediente)
    datos = [["Cultivo / Cobertura", "Color", "Pixeles", "Superficie (ha)", "% lote"]]
    for item in desglose[:12]:
        datos.append([
            str(item.get("cultivo", item.get("zona_municipio", ""))),
            str(item.get("color_hex", "")),
            str(item.get("pixeles_10m", "")),
            str(item.get("superficie_ha", "")),
            str(item.get("porcentaje_lote", item.get("ifa", ""))),
        ])
    t3 = Table(datos, colWidths=[280, 90, 90, 120, 90], repeatRows=1)
    t3.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0369A1")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
    ]))
    story += [t3, PageBreak(), Paragraph("5. Comportamiento histórico 2020 - actualidad", h2)]
    filas = _serie(expediente)
    tabla = [["Fecha", "NDVI", "NDTI", "BSI", "Lluvia mm", "ONI", "IFA", "Labranza"]]
    for f in filas[-60:]:
        tabla.append([
            f["fecha"], f"{float(f['ndvi']):.2f}", f"{float(f['ndti']):.2f}",
            f"{float(f['bsi']):.2f}", f"{float(f['precip_mm']):.0f}",
            f"{float(f['oni']):+.2f}", f"{float(f['ifa_historico']):.3f}", f["labranza"],
        ])
    t4 = Table(tabla, colWidths=[85, 60, 60, 60, 85, 65, 65, 110], repeatRows=1)
    t4.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#CBD5E1")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0D9488")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 7.2),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
    ]))
    story += [t4, Spacer(1, 12), Paragraph(f"Fuentes: {res['fuentes'] or 'fallback calibrado'}", normal)]

    doc.build(story)
    return str(path)

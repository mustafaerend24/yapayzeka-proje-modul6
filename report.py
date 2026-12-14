from pathlib import Path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from config import FEATURES, FIG_DIR, FIRST_YEAR, LAST_YEAR, ROOT, TARGET, TRAIN_END
from preprocessing import load_panel, temporal_split

REPORT_DIR = ROOT / "reports"
PDF_PATH = REPORT_DIR / "Modul6_Panel_Veri_Raporu.pdf"


def _styled_table(df: pd.DataFrame, col_widths=None) -> Table:
    data = [list(df.columns)] + df.values.tolist()
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e78")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.8),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bfbfbf")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f6fa")]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return tbl


def _add_image(story, img_path: Path, width_cm: float, height_cm: float, styles):
    if img_path.exists():
        story.append(Image(str(img_path), width=width_cm * cm, height=height_cm * cm))
        story.append(Spacer(1, 0.25 * cm))
    else:
        story.append(Paragraph(f"<i>[Gorsel bulunamadi: {img_path.name}]</i>", styles["Normal"]))


def build_report():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    d = load_panel()
    tr, te = temporal_split(d)
    n_countries = d.index.get_level_values(0).nunique()
    n_years = d.index.get_level_values(1).nunique()

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle", parent=styles["Title"], fontSize=16,
        textColor=colors.HexColor("#1f4e78"), spaceAfter=10
    )
    h1_style = ParagraphStyle(
        "H1", parent=styles["Heading1"], fontSize=12,
        textColor=colors.HexColor("#1f4e78"), spaceBefore=10, spaceAfter=6
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"], fontSize=9.3, leading=13, spaceAfter=6
    )

    story = []
    story.append(Paragraph("MODUL 6: PANEL VERI ANALIZI TEKNIK RAPORU", title_style))
    story.append(Paragraph("<b>Problem:</b> Kuresel Kisi Basi CO2 Emisyonu (Cevresel Kuznets Egrisi) Tahmini &amp; Ekonometrik Analiz", body_style))
    story.append(Spacer(1, 0.2 * cm))

    story.append(Paragraph("1. Veri Seti Ozeti ve Dengeli Panel Yapisi", h1_style))
    summary_text = (
        f"Calismada Dunya Bankasi World Development Indicators (WDI) veri tabanindan alinan ekonomik ve cevresel "
        f"gostergeler kullanilmistir. Tum yillari eksiksiz olan <b>{n_countries} ulke</b> ve <b>{n_years} yil "
        f"({FIRST_YEAR}-{LAST_YEAR})</b> icin toplam <b>{len(d):,} gozlemden</b> olusan tam dengeli (balanced) bir "
        f"panel olusturulmustur. Bagimli degisken <i>{TARGET}</i> (logaritmik kisi basi CO2 emisyonu), bagimsiz "
        f"degiskenler ise <i>{', '.join(FEATURES)}</i> olarak tanimlanmistir."
    )
    story.append(Paragraph(summary_text, body_style))

    prep_text = (
        f"<b>Veri Sizintisi Kontrolu ve Dogrulama Protokolleri:</b> Zaman boyutunda sizintiyi onlemek icin "
        f"<b>{FIRST_YEAR}-{TRAIN_END} ({len(tr):,} gozlem)</b> Egitim ve <b>{TRAIN_END+1}-{LAST_YEAR} "
        f"({len(te):,} gozlem)</b> Test olarak ayrilmistir. Ayrica hic gorulmemis ulkelere genelleme performansini "
        f"olcmek amaciyla 5-katli <b>GroupKFold</b> capraz dogrulama uygulanmistir."
    )
    story.append(Paragraph(prep_text, body_style))

    story.append(Paragraph("2. Ekonometrik Panel Modelleri ve Hausman Testi", h1_style))
    sum_path = REPORT_DIR / "panel_model_summary.csv"
    if sum_path.exists():
        sdf = pd.read_csv(sum_path)
        for c in ["R2_within", "R2_between", "R2_overall", "RMSE"]:
            sdf[c] = sdf[c].map(lambda x: f"{x:.3f}")
        for c in ["AIC", "BIC"]:
            sdf[c] = sdf[c].map(lambda x: f"{x:.1f}")
        sdf.columns = ["Model", "Within R2", "Between R2", "Overall R2", "AIC", "BIC", "RMSE"]
        story.append(_styled_table(sdf))
        story.append(Spacer(1, 0.25 * cm))

    haus_path = REPORT_DIR / "hausman.csv"
    if haus_path.exists():
        hdf = pd.read_csv(haus_path).iloc[0]
        haus_text = (
            f"<b>Hausman Spesifikasyon Testi Sonucu:</b> chi2({int(hdf['df'])}) = <b>{hdf['chi2']:.2f}</b>, "
            f"p-degeri = <b>{hdf['p_value']:.4g}</b> (min ozdeger = {hdf['min_eig(V_FE-V_RE)']:.2e}). "
            f"p &lt; 0.05 oldugundan birim etkilerin aciklayici degiskenlerle iliskisiz oldugu sifir hipotezi "
            f"reddedilmistir; dolayisiyla tutarli tahminci olan <b>Sabit Etkiler (Fixed Effects)</b> modeli "
            f"Rassal Etkiler (Random Effects) modeline tercih edilmistir."
        )
        story.append(Paragraph(haus_text, body_style))

    coef_path = REPORT_DIR / "panel_coefficients.csv"
    if coef_path.exists():
        cdf = pd.read_csv(coef_path, index_col=0).round(3).reset_index()
        cdf.columns = ["Degisken", "Pooled OLS", "Fixed Effects", "FE Std. Hata", "FE p-degeri", "Random Effects"]
        story.append(_styled_table(cdf))
        story.append(Spacer(1, 0.25 * cm))

    story.append(PageBreak())
    story.append(Paragraph("3. Ongoru Performansi Karsilastirmasi ve Hata Analizi", h1_style))
    comp_path = REPORT_DIR / "model_comparison.csv"
    if comp_path.exists():
        mdf = pd.read_csv(comp_path).round(3)
        mdf.columns = ["Model", "Test RMSE", "Test MAE", "Test R2", "Medyan Ulke RMSE", "MAPE (%)"]
        story.append(_styled_table(mdf))
        story.append(Spacer(1, 0.25 * cm))

    gk_path = REPORT_DIR / "groupkfold_unseen_countries.csv"
    if gk_path.exists():
        gkdf = pd.read_csv(gk_path, index_col=0).round(3).reset_index()
        gkdf.columns = ["Model (Gorulmemis Ulkeler - GroupKFold)", "Ortalama Log RMSE", "Std. Sapma"]
        story.append(_styled_table(gkdf))
        story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph(
        "<b>Hata Analizi Yorumu:</b> Ayni ulkelerin gelecek yillarini tahmin etmede (2018-2021) ulkeye ozgu sabit "
        "etkileri (alpha_i) yakalayan <b>Fixed Effects</b> ve <b>Random Effects</b> modelleri en dusuk RMSE ve MAPE "
        "hatalarini vermistir. Buna karsin <i>GroupKFold</i> protokolunde hic gorulmemis ulkelere genelleme yapilirken "
        "ulke sabit etkileri bilinmediginden <b>Gradient Boosting</b> dogrusal olmayan etkilesimleri ogrenerek "
        "Pooled OLS'e kiyasla belirgin ustunluk saglamistir.",
        body_style
    ))

    story.append(Paragraph("4. Oznitelik Onemi ve Model Aciklanabilirligi (SHAP & Permutation Importance)", h1_style))
    story.append(Paragraph(
        "<b>Karar Mekanizmasi Yorumu:</b> Gradient Boosting modeli uzerinde hesaplanan SHAP ve Permutation "
        "Importance sonuclarina gore kisi basi gelir (<i>log_gdp, log_gdp_sq</i>), yenilenebilir enerji payi "
        "(<i>renew</i>) ve sanayilesme orani (<i>industry</i>) emisyonlari belirleyen temel degiskenlerdir. "
        "Yenilenebilir enerji payi arttikca SHAP degerleri guclu bicimde negatife donerek CO2 emisyonunu azaltmakta, "
        "gelir ve sanayilesme artisi ise emisyonlari yukari cekmektedir.",
        body_style
    ))
    _add_image(story, FIG_DIR / "permutation_importance.png", 14.5, 8.2, styles)
    _add_image(story, FIG_DIR / "shap_summary.png", 14.5, 9.2, styles)

    doc = SimpleDocTemplate(
        str(PDF_PATH), pagesize=A4,
        leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm
    )
    doc.build(story)
    print("PDF rapor olusturuldu:", PDF_PATH)


if __name__ == "__main__":
    build_report()

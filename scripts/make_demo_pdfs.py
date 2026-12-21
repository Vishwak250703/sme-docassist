"""
Generate the two demo PDFs in data/demo/.

The company "Havelwerk Präzisionstechnik GmbH" is fictional. Using our own documents means:
- the public demo works without visitors uploading anything,
- there are no copyright questions,
- the evaluation set (eval/golden_set.json) has a known ground truth, page by page.

Run:  python scripts/make_demo_pdfs.py
"""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUT = Path(__file__).resolve().parent.parent / "data" / "demo"
styles = getSampleStyleSheet()
H1, H2, P = styles["Title"], styles["Heading2"], styles["BodyText"]

REPORT = [
    ("Havelwerk Präzisionstechnik GmbH – Geschäftsbericht 2025", [
        ("h", "1. Das Unternehmen im Überblick"),
        ("p", "Die Havelwerk Präzisionstechnik GmbH wurde 1998 in Berlin-Spandau gegründet und fertigt "
              "hochpräzise Dreh- und Frästeile für die Medizintechnik, den Schienenverkehr und die "
              "Industrieautomation. Geschäftsführerin ist seit 2019 Dr. Katrin Albers."),
        ("p", "Zum Stichtag 31.12.2025 beschäftigte das Unternehmen 214 Mitarbeitende an zwei Standorten: "
              "dem Hauptwerk in Berlin-Spandau und einem Montagestandort in Falkensee."),
        ("p", "Das Geschäftsjahr 2025 war geprägt von einer starken Nachfrage aus der Medizintechnik und "
              "der Inbetriebnahme eines neuen Bearbeitungszentrums."),
    ]),
    ("2. Finanzkennzahlen", [
        ("p", "Die wichtigsten Kennzahlen des Geschäftsjahres im Vergleich zum Vorjahr:"),
        ("t", [["Kennzahl", "2025", "2024"],
               ["Umsatzerlöse", "48,6 Mio. €", "43,1 Mio. €"],
               ["EBIT", "5,2 Mio. €", "4,1 Mio. €"],
               ["EBIT-Marge", "10,7 %", "9,5 %"],
               ["Eigenkapitalquote", "41 %", "38 %"],
               ["Auftragsbestand zum 31.12.", "31,4 Mio. €", "27,9 Mio. €"]]),
        ("p", "Der Umsatz stieg damit um 12,8 % gegenüber dem Vorjahr. Der Jahresüberschuss betrug "
              "3,6 Mio. €; davon werden 1,0 Mio. € an die Gesellschafter ausgeschüttet."),
    ]),
    ("3. Umsatz nach Segmenten und Märkten", [
        ("p", "Die Medizintechnik ist mit 21,9 Mio. € (45 % des Umsatzes) das größte Segment, gefolgt vom "
              "Schienenverkehr mit 15,6 Mio. € (32 %) und der Industrieautomation mit 11,1 Mio. € (23 %)."),
        # Segment-vs-overall trap (golden item q21): the segment figure comes first and is the more
        # prominent number, like the KfW-Mittelstandspanel case where a segment share was reported
        # as the overall one. The correct answer to "export share" is the overall 38 %.
        ("p", "Im Segment Medizintechnik erreichte der Exportanteil 52 %, getragen von Kunden in der Schweiz. "
              "Über alle Segmente hinweg lag der Exportanteil bei 38 %. Größter Auslandsmarkt war die Schweiz, "
              "gefolgt von Österreich und Polen. Der größte Einzelkunde machte 9 % des Umsatzes aus."),
    ]),
    ("4. Investitionen", [
        ("p", "Im Jahr 2025 investierte Havelwerk insgesamt 6,8 Mio. €. Größtes Einzelprojekt war ein neues "
              "Fünf-Achs-Bearbeitungszentrum in Halle 3 (Projektnummer HW-2025-0815), das im September 2025 "
              "in Betrieb genommen wurde und die Fräskapazität um rund 30 % erhöht."),
        ("p", "Zusätzlich wurde auf dem Dach des Hauptwerks eine Photovoltaikanlage mit 1,2 MWp installiert. "
              "Sie deckt etwa 28 % des jährlichen Strombedarfs."),
    ]),
    ("5. Personal und Nachhaltigkeit", [
        ("p", "Havelwerk bildet aktuell 18 Auszubildende in den Berufen Zerspanungsmechaniker/in und "
              "Industriekaufmann/-frau aus. Das Weiterbildungsbudget betrug 1.150 € pro Mitarbeitendem."),
        ("p", "Die CO2-Emissionen (Scope 1 und 2) sanken gegenüber 2023 um 17 % auf 2.940 Tonnen. "
              "Bis 2030 soll der Standort Spandau bilanziell klimaneutral betrieben werden."),
        ("p", "Die Krankenquote lag 2025 bei 4,9 %."),
    ]),
    ("6. Risiken und Ausblick 2026", [
        ("p", "Für 2026 erwartet die Geschäftsführung Umsatzerlöse zwischen 51 und 53 Mio. €. Als wesentliche "
              "Risiken gelten steigende Energiepreise und der Fachkräftemangel in der Zerspanung."),
        ("p", "Im dritten Quartal 2026 soll ein Servicebüro in Wrocław (Polen) eröffnet werden, um "
              "osteuropäische Bahnkunden näher zu betreuen."),
        ("p", "Abschlussprüfer für das Geschäftsjahr 2025 war die Spree Treuhand AG "
              "Wirtschaftsprüfungsgesellschaft, die einen uneingeschränkten Bestätigungsvermerk erteilte."),
    ]),
]

HANDBOOK = [
    ("Havelwerk Mitarbeiterhandbuch 2026", [
        ("h", "Arbeitszeit"),
        ("p", "Bei Havelwerk gilt Gleitzeit. Die Kernarbeitszeit ist montags bis donnerstags von 9:30 bis "
              "14:30 Uhr und freitags von 9:30 bis 12:30 Uhr. Die regelmäßige Wochenarbeitszeit beträgt 38 Stunden."),
        ("p", "Überstunden werden auf dem Gleitzeitkonto erfasst. Das Konto darf maximal 60 Plusstunden "
              "und 20 Minusstunden aufweisen."),
    ]),
    ("Urlaub", [
        ("p", "Alle Mitarbeitenden haben Anspruch auf 30 Urlaubstage pro Kalenderjahr. Urlaub von mehr als "
              "fünf Tagen am Stück ist mindestens vier Wochen im Voraus über das HR-Portal HavelNet zu beantragen."),
        ("p", "Resturlaub kann bis zum 31. März des Folgejahres genommen werden; danach verfällt er, sofern "
              "keine abweichende Vereinbarung nach Richtlinie RL-HR-017 getroffen wurde."),
    ]),
    ("Homeoffice", [
        ("p", "Mitarbeitende in Bürofunktionen können bis zu zwei Tage pro Woche im Homeoffice arbeiten. "
              "In der Fertigung ist Homeoffice aus betrieblichen Gründen nicht möglich."),
        ("p", "Für das Arbeiten von zu Hause zahlt Havelwerk eine Homeoffice-Pauschale von 30 € pro Monat. "
              "Laptop und Monitor stellt die IT-Abteilung bereit."),
    ]),
    ("Reisekosten und Kontakte", [
        ("p", "Dienstreisen mit der Bahn erfolgen in der 2. Klasse; ab einer einfachen Fahrzeit von vier Stunden "
              "ist die 1. Klasse erlaubt. Hotelkosten werden bis 120 € pro Nacht erstattet."),
        ("p", "Havelwerk übernimmt 75 % der Kosten des Deutschlandtickets als Jobticket."),
        ("p", "Ansprechpartnerin für alle Personalfragen ist Melanie Krüger (HR). Der IT-Support ist unter der "
              "internen Durchwahl 4400 erreichbar."),
    ]),
]


def build(path: Path, sections) -> None:
    story = []
    for i, (title, blocks) in enumerate(sections):
        if i:
            story.append(PageBreak())
        story.append(Paragraph(title, H1 if i == 0 else H2))
        story.append(Spacer(1, 0.4 * cm))
        for kind, content in blocks:
            if kind == "h":
                story.append(Paragraph(content, H2))
            elif kind == "p":
                story.append(Paragraph(content, P))
                story.append(Spacer(1, 0.25 * cm))
            elif kind == "t":
                t = Table(content, hAlign="LEFT")
                t.setStyle(TableStyle([
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF7")),
                ]))
                story.append(t)
                story.append(Spacer(1, 0.3 * cm))
    SimpleDocTemplate(str(path), pagesize=A4, title=sections[0][0]).build(story)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    build(OUT / "Havelwerk_Geschaeftsbericht_2025.pdf", REPORT)
    build(OUT / "Havelwerk_Mitarbeiterhandbuch_2026.pdf", HANDBOOK)
    print(f"Demo PDFs written to {OUT}")

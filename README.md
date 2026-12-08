# ClassWork AI

Datenschutzfreundliche Aktivitätsmeldung und KI-gestützte Bildschirminhalts-Klassifizierung für konzentriertes Lernen im Unterricht.

---

## Überblick

**ClassWork AI** unterstützt Lehrkräfte dabei, im Unterricht einen schnellen Überblick über den Lernfokus der Klasse zu behalten, ohne dauerhafte Video- oder Bildschirminhalts-Streams an das Lehrer-Dashboard zu übertragen. Schülerinnen und Schüler treten über einen 6-stelligen Raumcode einem Unterrichtsraum bei und können ihren Bildschirm freigeben oder Screenshots hochladen. Die Auswertung erfolgt mithilfe eines KI-Modells (Hugging Face CLIP oder ein eigenes Keras-/TensorFlow-Modell), und an das Lehrer-Dashboard wird lediglich der jeweilige Status (inklusive Freigabe-Indikator, Zeitstempel und Verlauf) übermittelt.

---

## Hauptfunktionen

- **Raumverwaltung für Lehrkräfte:**
  - Erstellung eines Unterrichtsraums mit zufälligem 6-stelligen Raumcode.
  - Übersicht aller verbundenen Schülerinnen und Schüler im Lehrer-Dashboard (inkl. optionaler Auto-Aktualisierung und manuellem Aktualisieren).
  - Detailansicht mit Aktivitäts-Historie pro Schüler sowie Möglichkeit, Schüler aus dem Raum zu entfernen oder den Raum zu schließen.
- **Schüler-Ansicht & Bildschirmfreigabe:**
  - Beitritt über Raumcode und Namen.
  - Bildschirmfreigabe über die Browser-Schnittstelle (`getDisplayMedia`) mit Statusabgleich sowie automatischer Screenshot-Erfassung im 30-Sekunden-Takt.
  - Zusätzlicher Bild-Upload (`PNG`, `JPG`, `JPEG`, `WEBP`) mit automatischer Klassifizierung und Übertragung des Ergebnisses an den Raum.
- **KI-Klassifizierung (3 Modi wählbar):**
  - **Automatisch:** Nutzt ein eigenes Modell (`keras_model.h5` + `labels.txt`), sofern vorhanden, und fällt andernfalls auf CLIP (`openai/clip-vit-base-patch32`) zurück.
  - **Eigenes Modell (`keras_model.h5`):** Lädt ein eigenes Klassifizierungsmodell (224×224 RGB, normalisiert auf `[-1, 1]`) und ordnet die erkannten Labels Statuskategorien zu.
  - **Standard CLIP-Modell:** Zero-Shot-Bildklassifizierung mit `openai/clip-vit-base-patch32`.

---

## Status-Kategorien und Symbole

| Symbol / Status | Bedeutung | Beschreibung |
| :--- | :--- | :--- |
| `🖥️` | Bildschirm geteilt | Zeigt an, dass der Schüler aktuell den Bildschirm freigegeben hat |
| `🟢` | Unterrichtsrelevant | Lernmaterialien, Arbeitsblätter, Notizen oder Unterrichtsanwendungen |
| `🟠` | Recherche | Suchmaschinen- oder Lexikon-/Recherchenutzung |
| `🔴` | Ablenkung | Spiele, soziale Medien, Video-Streams oder Chat-Oberflächen |
| `🟡` | Unsicher | Uneindeutige Darstellung, leere/unklare Inhalte oder geringe Konfidenz |

---

## Datenschutzkonzept

- **Keine Weitergabe von Bildschirminhalten an das Lehrer-Dashboard:** Es werden keine Live-Videostreams oder Screenshots an die Lehrkraft gesendet; im Raum werden Status, Status-Text, Freigabe-Symbol, Zeitstempel und Historie geführt.
- **Explizite Freigabe:** Die Bildschirmfreigabe startet erst nach Bestätigung durch den Nutzer über den Browser-Dialog und kann jederzeit beendet werden.

---

## Projektstruktur

```text
.
├── app.py                  # Hauptanwendung (Streamlit-UI, Freigabe-Logik, KI-Klassifizierung)
├── ClassWorkAILogo.png     # Optionales Logo der Anwendung
├── keras_model.h5          # Optionales eigenes Klassifizierungsmodell
├── labels.txt              # Optionales Label-Mapping zum eigenen Modell
└── README.md               # Projektdokumentation

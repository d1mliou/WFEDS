/* WFEDS web UI: interface language (Greek / English).
   The interface texts live in I18N. Texts that the server sends in Greek (the
   two result cards, geometry messages, errors, progress) are produced by fixed
   templates in agent.py / api.py; in English mode they are translated here by
   SERVER_EN, so the server code stays unchanged. The free-text reply of the
   agent is shown as the agent wrote it. */

"use strict";

const I18N = {
  el: {
    geomMode: "Τρόπος εισαγωγής γεωμετρίας",
    pin: "Pin", pinTitle: "Κλικ στον χάρτη προσθέτει pin",
    polygon: "Πολύγωνο", polyTitle: "Κλικ προσθέτει κορυφές, κλείσε το πολύγωνο όταν τελειώσεις",
    closePoly: "Κλείσιμο πολυγώνου", cancel: "Άκυρο",
    clear: "Καθαρισμός", clearTitle: "Καθαρίζει pins, πολύγωνα και συνομιλία",
    map: "Χάρτης", send: "Αποστολή", placeholder: "π.χ. Τι θα κάψει σε 6 ώρες;",
    idle: "Κλικ στον χάρτη για να δηλώσεις πού παρατηρήθηκε η φωτιά.",
    welcome:
      "<p>Δήλωσε τη γεωμετρία της φωτιάς στον χάρτη (pins ή πολύγωνο) και γράψε τι θέλεις να δούμε. Παραδείγματα:</p>" +
      '<p class="hint">«Τι θα κάψει σε 6 ώρες;»<br>«Τρέξε 12 ώρες με παράθυρο 20 km»<br>' +
      "«Ίδιο σημείο για τις 10 Αυγούστου 2024 το μεσημέρι»</p>" +
      '<p class="hint">Οι ώρες που γράφεις είναι τοπική ώρα. Χωρίς ώρα, χρησιμοποιείται η τωρινή (ζωντανή φωτιά).</p>',
    baseMap: "Χάρτης", baseSat: "Δορυφόρος", studyArea: "Όρια περιοχής μελέτης", fuel: "Καύσιμη ύλη",
    fuelTitle: "Καύσιμη ύλη (SVM)", fuel0: "Κωνοφόρα", fuel1: "Μεικτό δάσος", fuel2: "Πλατύφυλλα",
    fuel3: "Λοιπές δασικές", fuel4: "Μη δάσος",
    error: "Σφάλμα: ",
    polyMin: "Ένα πολύγωνο θέλει τουλάχιστον 3 κορυφές. Συνέχισε να προσθέτεις σημεία.",
    polyDraft: "Πολύγωνο σε εξέλιξη: {0} κορυφές. ",
    polyReady: "Πάτησε «Κλείσιμο πολυγώνου» για καταχώρηση.", polyMore: "Πρόσθεσε τουλάχιστον 3.",
    stOk: "με διαδρομή", stCut: "αποκλεισμένος", stImp: "στο μέτωπο",
    play: "Αναπαραγωγή", closeResults: "Κλείσιμο αποτελεσμάτων", noCensus: "χωρίς απογραφή",
    hourLabel: "+{0} ώ · {1} km² · σε κίνδυνο {2} (διαδρομή {3}, αποκλ. {4}, μέτωπο {5})",
    hourShort: "+{0} ώ",
    lgFire: "Προσομοιωμένη φωτιά, ώρες από την έναρξη", lgSettlements: "Οικισμοί σε κίνδυνο",
    lgOk: "Με διαδρομή", lgCut: "Αποκλεισμένος", lgImp: "Στο μέτωπο",
    lgDest: "Προορισμός διαδρομής", lgRoute: "Διαδρομή", lgStudy: "Όρια περιοχής μελέτης",
    finalMap: "Τελικός χάρτης", dashboard: "Πλήρες dashboard σε νέα καρτέλα",
    gisTitle: "Λήψεις GIS (GeoJSON · ΕΓΣΑ87/2100)",
    gis1: "Ζώνες ανά ώρα (πολύγωνα)", gis2: "Μέτωπα ανά ώρα (γραμμές)",
    gis3: "Οικισμοί με ώρα εκκένωσης", gis4: "Οδικό δίκτυο με διαδρομές εκκένωσης",
    translating: "Μετάφραση...", translateFailed: "Η μετάφραση δεν είναι διαθέσιμη. Εμφανίζεται το αρχικό κείμενο.",
    sending: "Αποστολή...", busy: "Τρέχει ήδη μια συνομιλία. Περίμενε να ολοκληρωθεί.",
    streamLost: "Η ροή ενημέρωσης διακόπηκε. Το σενάριο ίσως ολοκληρώνεται στο παρασκήνιο.",
    restored: "Επαναφορά συνεδρίας: {0} pins, {1} πολύγωνα.",
    running: "Ένα σενάριο τρέχει ήδη σε αυτή τη συνεδρία. Η σελίδα δεν μπορεί να επανασυνδεθεί στη ροή του, περίμενε λίγα λεπτά και πάτησε ανανέωση.",
  },
  en: {
    geomMode: "Geometry input mode",
    pin: "Pin", pinTitle: "A click on the map adds a pin",
    polygon: "Polygon", polyTitle: "A click adds vertices, close the polygon when done",
    closePoly: "Close polygon", cancel: "Cancel",
    clear: "Clear", clearTitle: "Clears pins, polygons and conversation",
    map: "Map", send: "Send", placeholder: "e.g. What will burn in 6 hours?",
    idle: "Click on the map to mark where the fire was observed.",
    welcome:
      "<p>Mark the fire geometry on the map (pins or polygon) and write what you want to examine. Examples:</p>" +
      '<p class="hint">"What will burn in 6 hours?"<br>"Run 12 hours with a 20 km window"<br>' +
      '"Same point for 10 August 2024 at noon"</p>' +
      '<p class="hint">The times you write are local time. Without a time, the current time is used (live fire).</p>',
    baseMap: "Map", baseSat: "Satellite", studyArea: "Study-area boundary", fuel: "Fuel",
    fuelTitle: "Fuel (SVM)", fuel0: "Conifers", fuel1: "Mixed forest", fuel2: "Broadleaves",
    fuel3: "Other forest", fuel4: "Non-forest",
    error: "Error: ",
    polyMin: "A polygon needs at least 3 vertices. Keep adding points.",
    polyDraft: "Polygon in progress: {0} vertices. ",
    polyReady: 'Press "Close polygon" to submit.', polyMore: "Add at least 3.",
    stOk: "with route", stCut: "cut off", stImp: "at the fire front",
    play: "Play", closeResults: "Close results", noCensus: "no census",
    hourLabel: "+{0} h · {1} km² · at risk {2} (with route {3}, cut off {4}, at the fire front {5})",
    hourShort: "+{0} h",
    lgFire: "Simulated fire, hours from start", lgSettlements: "Settlements at risk",
    lgOk: "With route", lgCut: "Cut off", lgImp: "At the fire front",
    lgDest: "Eligible destination", lgRoute: "Route", lgStudy: "Study-area boundary",
    finalMap: "Final map", dashboard: "Full dashboard in a new tab",
    gisTitle: "GIS downloads (GeoJSON · GGRS87/2100)",
    gis1: "Hourly zones (polygons)", gis2: "Hourly fronts (lines)",
    gis3: "Settlements with evacuation hour", gis4: "Road network with evacuation routes",
    translating: "Translating...", translateFailed: "Translation is not available. The original reply is shown.",
    sending: "Sending...", busy: "A conversation is already running. Wait for it to finish.",
    streamLost: "The update stream was interrupted. The scenario may be completing in the background.",
    restored: "Session restored: {0} pins, {1} polygons.",
    running: "A scenario is already running in this session. The page cannot reconnect to its stream; wait a few minutes and reload.",
  },
};

/* Server-side Greek templates -> English. Order matters (specific first). */
const SERVER_EN = [
  [/ΠΑΡΑΜΕΤΡΟΙ ΣΕΝΑΡΙΟΥ/g, "SCENARIO PARAMETERS"],
  [/Τύπος: 1 pin \(αποτύπωμα ~375 μ\.\)/g, "Type: 1 pin (footprint ~375 m)"],
  [/Τύπος: μέτωπο \((\S+) κελιά\)/g, "Type: front ($1 cells)"],
  [/Τύπος: (\S+) ανεξάρτητα μέτωπα \((\S+) κελιά συνολικά\)/g, "Type: $1 independent fronts ($2 cells in total)"],
  [/Τύπος: σενάριο αναφοράς: /g, "Type: reference scenario: "],
  [/Τύπος:/g, "Type:"],
  [/Σημεία:/g, "Points:"],
  [/Παράθυρο:/g, "Window:"],
  [/κελιά των 30 μ\./g, "cells of 30 m"],
  [/Ορίζοντας: (\S+) ώρες/g, "Horizon: $1 hours"],
  [/Έναρξη:/g, "Start:"],
  [/ώρα Ελλάδας/g, "local time"],
  [/Καιρός:/g, "Weather:"],
  [/ιστορικό \+ ΠΡΟΓΝΩΣΗ Open-Meteo \(μεταβατικό, λιγότερο σίγουρο για το προγνωστικό κομμάτι\)/g,
    "archive + Open-Meteo FORECAST (transitional, less certain for the forecast part)"],
  [/ΠΡΟΓΝΩΣΗ Open-Meteo \(λιγότερο σίγουρη από το ιστορικό αρχείο\)/g,
    "Open-Meteo FORECAST (less certain than the historical archive)"],
  [/ιστορικό ERA5\/Open-Meteo/g, "ERA5/Open-Meteo archive"],
  [/άνεμος/g, "wind"],
  [/FWI υπολογισμένο/g, "FWI computed"],
  [/Μοντέλο: ελεύθερο κάψιμο \(χειρότερο σενάριο, χωρίς κατάσβεση\)/g,
    "Model: free burning (worst case, no suppression)"],
  [/(\S+) λεπτά/g, "$1 min"],
  [/ΑΠΟΤΕΛΕΣΜΑ - τελική ώρα/g, "RESULT, final hour"],
  [/Καμένη έκταση:/g, "Burned area:"],
  [/Σε κίνδυνο: (\S+) οικισμοί \(~(\S+) κάτοικοι\)/g,
    (m, n, pop) => "At risk: " + n + " settlements (~" + pop.replace(/\./g, ",") + " residents)"],
  [/Εκκενώνονται:/g, "With route:"],
  [/Αποκλεισμένοι:/g, "Cut off:"],
  [/Στο μέτωπο:/g, "At the fire front:"],
  [/Κλειστά τμήματα δρόμων:/g, "Closed road links:"],
  [/Μεγαλύτερη διαδρομή:/g, "Longest route:"],
  [/Μέτωπο κλάσης 4 \(μόνο έμμεση καταπολέμηση\):/g, "Class 4 front (indirect attack only):"],
  [/Ένα pin = σημειακή έναυση\./g, "One pin = point ignition."],
  [/Πολύγωνο ([\d.]+) km² → (\d+) σημεία σποράς\./g, "Polygon $1 km² → $2 seed points."],
  [/(\d+) πολύγωνο\/α/g, "$1 polygon(s)"],
  [/= ένα ενιαίο μέτωπο\./g, "= one connected front."],
  [/= (\d+) ξεχωριστές φωτιές - ενώνονται μόνο σημεία έως ~(\d+) μ\. μεταξύ τους· για ενιαίο μέτωπο στείλε ενδιάμεσα pins\./g,
    "= $1 separate fires - only points up to ~$2 m apart are joined; for one connected front add pins in between."],
  [/= (\d+) ξεχωριστές φωτιές \(ενώνονται μόνο σημεία έως ~(\d+) μ\. μεταξύ τους\)\./g,
    "= $1 separate fires (only points up to ~$2 m apart are joined)."],
  [/Το (pin|πολύγωνο) απέχει ([\d.]+) km από την υπόλοιπη γεωμετρία - πάνω από το μέγιστο παράθυρο \((\d+) km\)\.[^]*/g,
    (m, w, d, k) => "The " + (w === "pin" ? "pin" : "polygon") + " is " + d +
      " km away from the rest of the geometry - beyond the maximum window (" + k + " km). Check whether it is a wrong point."],
  [/Καθαρίστηκαν τα pins, τα πολύγωνα και η συνομιλία\./g, "Pins, polygons and conversation cleared."],
  [/Μη έγκυρο πολύγωνο \(μηδενικό εμβαδόν ή αυτοτεμνόμενο\)\./g, "Invalid polygon (zero area or self-intersecting)."],
  [/Πολύ μεγάλο πολύγωνο \((\d+) km² → (\d+) σημεία σποράς, όριο (\d+)\)\. Σχεδίασε μικρότερο μέτωπο\./g,
    "Polygon too large ($1 km² → $2 seed points, limit $3). Draw a smaller front."],
  [/Ένα πολύγωνο θέλει τουλάχιστον 3 κορυφές\./g, "A polygon needs at least 3 vertices."],
  [/Τρέχει ήδη μια συνομιλία σε αυτή τη συνεδρία - περίμενε να ολοκληρωθεί\./g,
    "A conversation is already running in this session - wait for it to finish."],
  [/Ρύθμιση LLM:/g, "LLM configuration:"],
  [/Τρέχω το σενάριο/g, "Running the scenario"],
];

/* Pictographs are not shown in either language (U+2715, the close mark of the
   interface itself, is not server text and never passes through here). */
const PICTO = /[\u{1F000}-\u{1FAFF}\u{2300}-\u{23FF}\u{2600}-\u{27BF}\u{2B00}-\u{2BFF}\u{FE0F}]\s?/gu;

function wfedsT(lang, key, ...args) {
  let s = (I18N[lang] && I18N[lang][key] !== undefined) ? I18N[lang][key] : I18N.el[key];
  if (s === undefined) return key;
  args.forEach((v, i) => { s = s.replace("{" + i + "}", v); });
  return s;
}

/* Server text -> display text for the chosen language. */
function wfedsServerText(lang, s) {
  if (typeof s !== "string") return s;
  let out = s.replace(PICTO, "");
  if (lang === "en") SERVER_EN.forEach(([re, rep]) => { out = out.replace(re, rep); });
  return out;
}

if (typeof module !== "undefined") module.exports = { I18N, SERVER_EN, wfedsT, wfedsServerText };

"use strict";

/*
 * FlyerSnap review page controller.
 *
 * The page moves through four sections inside <main>, and only one is visible
 * at a time:
 *   home   -> choose a flyer, drop a file or try the sample, and pick local OCR or OpenAI vision
 *   busy   -> the image is being scanned by the local server (POST /scan)
 *   review -> flyer preview and OCR text on the left, editable fields on the right
 *   done   -> confirmed summary, copy to clipboard and calendar (.ics) export
 *
 * Nothing is stored: cancelling or refreshing discards the scan. Model
 * suggestions in `scan` are kept separate from the user's edits, which live
 * only in the form inputs until confirmation copies them into `confirmed`.
 * Calendar maths and file writing live in calendar.js (global flyerCalendar).
 */

/** Shorthand for document.getElementById. */
const el = id => document.getElementById(id);
/** Form input IDs, which match the field names returned by the server. */
const fields = ["title", "date", "start_time", "location", "admission_description"];
/**
 * Show the privacy warning when OpenAI vision is selected, and hide the
 * "Runs locally" badge in the header, which would no longer be true.
 */
function updateMode() {
  const online = el("mode").value === "vlm";
  el("privacy").hidden = !online;
  document.querySelector(".local").hidden = online;
}
el("mode").onchange = updateMode;
updateMode();
/** Scrollable container around the flyer preview. */
const viewport = el("viewport");
// pending: AbortController of the scan in flight (null when idle).
// scan: the server's response for the current flyer (suggestions, OCR lines, preview).
// confirmed: snapshot of the fields the user confirmed, or null while editing.
let pending, scan, confirmed;
/** Current zoom factor for the preview, from 1 (fit) to 4. */
let scale = 1;

/**
 * Display one page section and hide the others. Focus moves to its heading so
 * screen readers announce the change, and the window scrolls back to the top.
 * @param {string} id Section ID: "home", "busy", "review" or "done".
 */
function show(id) {
  for (const section of document.querySelectorAll("main > section")) {
    section.hidden = section.id !== id;
  }
  el(id).querySelector("h1,h2").focus();
  window.scrollTo(0, 0);
}

/**
 * Throw away the current scan and every edit, and return to the home screen.
 * Used by every Cancel button and after a failed scan. An unfinished request
 * is aborted so its late response is ignored.
 */
function discard() {
  pending?.abort();
  pending = scan = confirmed = null;
  resetExport();
  el("preview").removeAttribute("src");
  el("eventForm").reset();
  el("title").setCustomValidity("");
  el("file").value = "";
  // Each new review starts in local mode, so an image is never sent online by accident.
  el("mode").value = "ocr";
  updateMode();
  // Empty every element whose content is generated per scan.
  for (const id of ["ocr", "summary", "filename", "photoDate", "finalTitle", "copied",
                    "busyName", "error", "scopeTitle", "reason", "hints"]) {
    el(id).replaceChildren();
  }
  // Remove the "Original suggestion" notes added under each field by checkFields().
  el("eventForm").querySelectorAll(".field small").forEach(note => note.remove());
  el("error").hidden = true;
  show("home");
}

/** Show an error message on the home screen (an ARIA alert region). */
function error(message) {
  el("error").textContent = message;
  el("error").hidden = false;
}

/**
 * Upload one image to the local server and open the review screen with the result.
 *
 * Only one scan can run at a time. If the user cancels while waiting, `pending`
 * no longer matches this request and the response is silently dropped.
 * @param {File|undefined} file Image chosen, dropped or generated from the sample.
 */
async function read(file) {
  if (!file || pending || scan) return;
  // The server enforces the same 20 MB limit; checking here gives a faster message.
  if (!file.size || file.size > 20 * 1024 * 1024) return error("Choose an image between 1 byte and 20 MB.");
  const request = new AbortController();
  pending = request;
  el("busyName").textContent = file.name;
  show("busy");
  try {
    // The custom header lets the server reject cross-site form posts.
    const headers = {"X-FlyerSnap": "scan"};
    // Online mode is opt-in per scan and sent explicitly.
    if (el("mode").value === "vlm") headers["X-FlyerSnap-Mode"] = "vlm";
    const response = await fetch("/scan", {method: "POST", headers, body: file, signal: request.signal});
    const result = await response.json();
    if (pending !== request) return;
    if (!response.ok) throw new Error(result.error);
    // The server returns an upright, metadata-free JPEG preview with the same
    // pixels the OCR engines read, so line boxes line up with the image.
    el("preview").src = "data:image/jpeg;base64," + result.preview;
    await el("preview").decode();
    if (pending !== request) return;
    scan = result;
    pending = null;
    el("filename").textContent = file.name;
    // The admission description is only produced by the online model.
    el("admissionRow").hidden = result.prediction.mode !== "vlm";
    el("photoDate").textContent = el("admissionRow").hidden ? "Local OCR" : "OpenAI vision";
    // Prefer RapidOCR text when it found anything, otherwise show Tesseract.
    el("engine").value = result.lines.rapid.length ? "rapid" : "tess";
    renderLines();
    describeScope();
    fill(true);
    show("review");
    showText(false);
    fit();
  } catch (err) {
    if (request.signal.aborted) return;
    discard();
    // A TypeError from fetch means the server could not be reached at all.
    error(err instanceof TypeError ? "Check that the local scanner is running and try again." : err.message);
  }
}

// ----- Home screen: help, cancel, file picker, drag and drop, sample flyer -----

el("helpButton").onclick = () => el("info").showModal();
document.querySelectorAll(".cancel").forEach(button => button.onclick = discard);
el("pick").onclick = () => el("file").click();
el("file").onchange = event => {
  read(event.target.files[0]);
  // Reset so choosing the same file again still fires a change event.
  event.target.value = "";
};
// Stop the browser from opening a file dropped anywhere outside the drop zone.
for (const event of ["dragover", "drop"]) window.addEventListener(event, e => e.preventDefault());
el("drop").ondragover = () => el("drop").classList.add("drag");
el("drop").ondragleave = () => el("drop").classList.remove("drag");
el("drop").ondrop = e => {
  el("drop").classList.remove("drag");
  if (e.dataTransfer.files.length !== 1) return error("Drop one flyer at a time.");
  read(e.dataTransfer.files[0]);
};

/**
 * Scan the built-in sample poster. The SVG shown on the home screen is drawn
 * onto a canvas and uploaded as a PNG, exactly like a user's file.
 */
el("sample").onclick = async () => {
  const poster = document.querySelector(".front");
  try {
    await poster.decode();
    const canvas = document.createElement("canvas");
    // 1440 x 1872 keeps the poster's 720:936 aspect ratio at a size OCR can read.
    canvas.width = 1440;
    canvas.height = 1872;
    canvas.getContext("2d").drawImage(poster, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
    if (!blob) throw new Error();
    read(new File([blob], "Jazz Night.png", {type: "image/png"}));
  } catch {
    error("Could not load the sample flyer. Try choosing an image.");
  }
};

// ----- Flyer preview: fit, zoom and line highlighting -----

/**
 * Size the preview so that at scale 1 the whole flyer fits inside the viewport
 * (minus its 14 px padding on each side), then apply the zoom factor. Also
 * enables or disables the zoom buttons at the limits.
 */
function resize() {
  if (!scan || !viewport.clientWidth) return;
  const image = el("preview");
  const width = Math.min(viewport.clientWidth - 28,
    (viewport.clientHeight - 28) * image.naturalWidth / image.naturalHeight);
  el("pictureBox").style.width = width * scale + "px";
  el("minus").disabled = scale <= 1;
  el("plus").disabled = scale >= 4;
}

/**
 * Zoom to `value` (clamped to 1 to 4) and scroll so that the point (x, y),
 * given as fractions of the image size, ends up in the middle of the viewport.
 */
function zoom(value, x = 0.5, y = 0.5) {
  scale = Math.max(1, Math.min(value, 4));
  resize();
  const image = el("pictureBox").getBoundingClientRect();
  const view = viewport.getBoundingClientRect();
  viewport.scrollBy(image.left - view.left + x * image.width - view.width / 2,
                    image.top - view.top + y * image.height - view.height / 2);
}

/** Return to the whole-flyer view and clear any line highlight. */
function fit() {
  el("highlight").hidden = true;
  zoom(1);
}

window.addEventListener("resize", resize);
el("fit").onclick = fit;
el("minus").onclick = () => zoom(scale - 0.5);
el("plus").onclick = () => zoom(scale + 0.5);

/**
 * Switch the left panel between the flyer image and the detected-text list.
 * aria-pressed keeps the two tab buttons accessible as toggle buttons.
 * @param {boolean} text True to show the OCR text list.
 */
function showText(text) {
  el("textTab").setAttribute("aria-pressed", String(text));
  el("flyerTab").setAttribute("aria-pressed", String(!text));
  el("transcript").hidden = !text;
  viewport.hidden = el("zoom").hidden = text;
  if (!text) resize();
}

/**
 * Jump from an OCR line to where it appears on the flyer. Line boxes are
 * fractions of the preview size, so they map straight onto CSS percentages.
 * The zoom makes the line fill about 90% of the width, capped at 2x.
 * @param {{x:number,y:number,w:number,h:number}} line Normalised box.
 */
function locate(line) {
  showText(false);
  const highlight = el("highlight");
  Object.assign(highlight.style, {left: line.x * 100 + "%", top: line.y * 100 + "%",
    width: line.w * 100 + "%", height: line.h * 100 + "%"});
  highlight.hidden = false;
  zoom(Math.min(2, 0.9 / line.w), line.x + line.w / 2, line.y + line.h / 2);
  viewport.focus({preventScroll: true});
}

/**
 * List the text lines from the selected OCR engine as buttons. Clicking a line
 * locates it on the flyer. textContent is used, so OCR text is never parsed as HTML.
 */
function renderLines() {
  const lines = scan.lines[el("engine").value];
  const list = el("ocr");
  list.replaceChildren();
  if (!lines.length) list.textContent = "No readable lines. Check the other source or use the flyer.";
  for (const line of lines) {
    const button = document.createElement("button");
    button.textContent = line.text;
    button.onclick = () => locate(line);
    list.append(button);
  }
}

el("engine").onchange = renderLines;
el("flyerTab").onclick = () => showText(false);
el("textTab").onclick = () => showText(true);

// ----- Event details form -----

/**
 * Turn the scope classifier's verdict into a warning box. Anything other than
 * a confident single event also requires the user to tick "I checked that the
 * details describe one event" before confirming. A specific `reason` takes
 * priority over the general `status`.
 */
function describeScope() {
  const {status, reason} = scan.prediction;
  const warnings = {
    needs_selection: ["Several schedules detected", "Choose one session and check its date, time and venue together."],
    out_of_scope: ["This may be a service or notice", "Cancel unless you can identify a specific event."],
    uncertain: ["Is this one event?", "Check the flyer before using these suggestions."],
    by_appointment: ["By appointment", "Keep the sessions together as one event. Leave unlisted dates and times blank."]
  };
  const warning = warnings[reason] || warnings[status];
  el("scope").hidden = !warning;
  el("scopeTitle").textContent = warning?.[0] || "";
  el("reason").textContent = warning?.[1] || "";
  el("overrideRow").hidden = status === "single_event";
  el("override").required = status !== "single_event";
}

/** The model's suggestion for a field, with "none" (not printed) shown as blank. */
function suggestion(key) {
  const value = scan.prediction.fields[key];
  return !value || value === "none" ? "" : value;
}

/**
 * Fill every input with the model's suggestions (restore = true, used by Reset
 * and on first load) or clear them all (restore = false, used by Clear fields).
 */
function fill(restore) {
  for (const key of fields) {
    el(key).value = restore ? suggestion(key) : "";
  }
  checkFields();
}

/** The user's current edits, trimmed, keyed by field name. */
function current() {
  return Object.fromEntries(fields.map(key => [key, el(key).value.trim()]));
}

/**
 * Re-run after every edit. It:
 *  - requires a title (the native form validation blocks Confirm without one),
 *  - clears both acknowledgement boxes, so any edit needs a fresh confirmation,
 *  - marks empty core fields and shows the original suggestion under each edited field,
 *  - asks the user to acknowledge missing date, start time or venue,
 *  - writes short review hints about inferred years and suspicious venues.
 */
function checkFields() {
  const draft = current();
  el("title").setCustomValidity(draft.title ? "" : "Enter the event title.");
  el("override").checked = el("incomplete").checked = false;
  for (const key of fields) {
    const parent = el(key).parentElement;
    // The admission description is optional, so it is never flagged as missing.
    parent.classList.toggle("missing", !draft[key] && key !== "admission_description");
    // Create the "Original suggestion" note once, then reuse it.
    let note = parent.querySelector("small");
    if (!note) {
      note = document.createElement("small");
      parent.append(note);
    }
    const original = suggestion(key);
    note.hidden = draft[key] === original;
    note.textContent = "Original suggestion · " + (original || "Blank");
  }
  const missing = [];
  if (!draft.date) missing.push("date");
  if (!draft.start_time) missing.push("start time");
  if (!draft.location) missing.push("venue");
  // A required checkbox: the record can be confirmed incomplete, but only on purpose.
  el("incompleteRow").hidden = !missing.length;
  el("incomplete").required = Boolean(missing.length);
  const hints = [];
  if (missing.length) hints.push("Missing " + missing.join(", ") + ".");
  // All OCR text from both engines, used to look for a printed room number.
  const text = Object.values(scan.lines).flat().map(line => line.text).join("\n");
  // The server guessed the year from today's date; warn while the guess is unedited.
  if (scan.prediction.year_inferred && draft.date && draft.date === suggestion("date")) {
    hints.push("Inferred year needs review. Check the date against the flyer.");
  }
  // Lower-case letters and digits only, for loose comparisons.
  const compact = value => value.toLowerCase().replace(/\W/g, "");
  // The first "Room 123" or "Rm. B12" style token anywhere in the OCR text.
  const room = /\b(?:room|rm)\.?\s*([a-z]?\d+\w*)/i.exec(text);
  // At most one venue hint, in priority order: title copied into the venue,
  // a printed room missing from the venue, then a venue with no number at all.
  if (draft.location && compact(draft.title) && compact(draft.location) === compact(draft.title)) {
    hints.push("The venue looks like the title. Check where the event takes place.");
  } else if (draft.location && room && !compact(draft.location).includes(compact(room[1]))) {
    hints.push("Check whether " + room[0] + " belongs in the venue.");
  } else if (draft.location && !/\d|online|zoom|virtual/i.test(draft.location)) {
    hints.push("Check the flyer for a room or street number.");
  }
  el("hints").textContent = hints.join(" ");
}

fields.forEach(key => el(key).addEventListener("input", checkFields));
el("restore").onclick = () => fill(true);
el("clear").onclick = () => {
  fill(false);
  el("title").focus();
};

/**
 * Label and value pairs for the confirmed summary and the clipboard text.
 * Empty fields read "Unspecified"; admission appears only when provided.
 */
function details(record) {
  return [
    ["Date", record.date || "Unspecified"],
    ["Start time", record.start_time || "Unspecified"],
    ["Venue", record.location || "Unspecified"],
    ...(record.admission_description ? [["Admission", record.admission_description]] : [])
  ];
}

/**
 * Confirm details. The browser has already enforced the required title and
 * acknowledgement boxes. Freeze a copy of the fields, start a fresh export
 * state and show the summary as a definition list.
 */
el("eventForm").onsubmit = event => {
  event.preventDefault();
  confirmed = current();
  resetExport();
  el("finalTitle").textContent = confirmed.title;
  el("summary").replaceChildren();
  for (const [label, value] of details(confirmed)) {
    const term = document.createElement("dt");
    const description = document.createElement("dd");
    term.textContent = label;
    description.textContent = value;
    el("summary").append(term, description);
  }
  show("done");
};

// ----- Confirmed screen: edit again and copy -----

/** Go back to editing. The confirmation and any export approval are dropped. */
el("edit").onclick = () => {
  confirmed = null;
  resetExport();
  el("copied").textContent = "";
  show("review");
  resize();
};
/**
 * Copy the title and details as plain text. If the user edits again before the
 * clipboard write finishes, the stale status message is not shown.
 */
el("copyButton").onclick = async () => {
  const record = confirmed;
  const lines = details(record).map(([key, value]) => key + ": " + value);
  try {
    await navigator.clipboard.writeText([record.title, ...lines].join("\n"));
    if (record === confirmed) el("copied").textContent = "Details copied.";
  } catch {
    if (record === confirmed) el("copied").textContent = "Select the details above to copy them manually.";
  }
};

// ----- Calendar export -----

/** Common zones listed first (Champaign and West Lafayette lead), then every zone the browser knows. */
const zones = ["America/Chicago", "America/Indiana/Indianapolis", "America/New_York",
  "America/Denver", "America/Los_Angeles", "UTC"];
for (const name of new Set([...zones, ...(Intl.supportedValuesOf?.("timeZone") || [])])) {
  el("zone").add(new Option(name.replaceAll("_", " "), name));
}
/** iCalendar UID for the current confirmed snapshot; reused by repeat downloads. */
let uid;

/**
 * Reset the export panel whenever the confirmed record changes. A new snapshot
 * gets a new UID. Incomplete records show the "blocked" message instead of the
 * options. There is deliberately no default time zone.
 */
function resetExport() {
  uid = confirmed ? crypto.randomUUID() : null;
  el("blocked").hidden = flyerCalendar.complete(confirmed);
  el("options").hidden = !el("blocked").hidden;
  el("zone").value = "";
  chooseZone();
}

/**
 * After a time zone is chosen, list the valid UTC starts. One start is
 * selected automatically, two (a repeated hour) require a choice, and none
 * (a skipped hour) shows an explanation instead.
 */
function chooseZone() {
  const zone = el("zone").value;
  const choices = flyerCalendar.starts(confirmed, zone);
  el("repeat").hidden = choices.length < 2;
  el("occurrence").replaceChildren(new Option("Select an occurrence", ""));
  for (const [i, ms] of choices.entries()) {
    const label = (i ? "Second" : "First") + " · " + new Date(ms).toISOString().slice(11, 16) + " UTC";
    el("occurrence").add(new Option(label, String(ms)));
  }
  if (choices.length === 1) el("occurrence").selectedIndex = 1;
  el("clockHint").textContent = zone && !choices.length
    ? "This local time does not exist in the selected zone. Check the clock change or edit the start."
    : "The file includes the start time only. Set an end time in your calendar if needed.";
  invalidate();
}

/**
 * Any change to the zone or occurrence withdraws the user's confirmation, so
 * the download button is only ever enabled for the exact settings that were checked.
 */
function invalidate() {
  el("verified").checked = false;
  el("verified").disabled = !el("occurrence").value;
  el("download").disabled = true;
}
el("zone").onchange = chooseZone;
el("occurrence").onchange = invalidate;
el("verified").onchange = () => {
  el("download").disabled = !el("verified").checked || el("verified").disabled;
};
/**
 * Generate the .ics file in the browser and trigger a download through a
 * temporary object URL. calendar.js repeats every check before writing.
 */
el("download").onclick = () => {
  if (!confirmed || !el("occurrence").value || el("download").disabled) return;
  const data = flyerCalendar.build(confirmed, el("zone").value, Number(el("occurrence").value),
    el("verified").checked, uid);
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([data], {type: "text/calendar;charset=utf-8"}));
  link.download = "FlyerSnap-" + confirmed.date + ".ics";
  link.click();
  // Release the object URL once the download has had time to start.
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
};

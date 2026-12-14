"use strict";

/*
 * FlyerSnap calendar export.
 *
 * Turns a confirmed review record into a single-event iCalendar (.ics) file.
 * Everything runs in the browser: there is no calendar account, server-side
 * storage or extra dependency. The module is also loaded by Node for the
 * tests in test_calendar.cjs, so it avoids any DOM access.
 *
 * Public API (returned at the bottom of the closure):
 *   complete(record)                 -> true when every required field is filled
 *   starts(record, zone)             -> candidate UTC start instants (ms) for the wall clock
 *   build(record, zone, instant, checked, uid) -> the .ics text, or throws if unconfirmed
 */
// Convert the venue's wall clock to candidate UTC instants independently of
// the computer's local zone. Check offsets on both sides of a DST transition.
const flyerCalendar = (() => {
  /**
   * A record can be exported only when title, venue, date and start time are
   * all present. The literal string "none" (the model's "not printed" marker)
   * counts as missing, as does whitespace.
   * @param {object|null} record Confirmed review fields.
   * @returns {boolean}
   */
  function complete(record) {
    return ["title", "location", "date", "start_time"].every(key =>
      record?.[key]?.trim() && record[key].trim().toLowerCase() !== "none");
  }

  /**
   * Find every UTC instant at which the venue's clock reads record.date at
   * record.start_time.
   *
   * The usual result is one instant. A local time skipped by a spring-forward
   * change gives zero instants (export is blocked), and a time repeated by a
   * fall-back change gives two (the user must pick one). The browser's own
   * time zone never affects the answer.
   *
   * @param {object|null} record Needs date (YYYY-MM-DD) and start_time (HH:MM).
   * @param {string} zone IANA zone of the venue, e.g. "America/Chicago".
   * @returns {number[]} Sorted epoch milliseconds; empty when invalid or nonexistent.
   */
  function starts(record, zone) {
    // Reject incomplete records, a missing zone and malformed date or time text.
    if (!complete(record) || !zone || !/^\d{4}-\d\d-\d\d$/.test(record.date) ||
        !/^\d\d:\d\d$/.test(record.start_time)) return [];
    // Treat the wall clock as if it were UTC to get a plain number to compare against.
    const local = record.date + "T" + record.start_time + ":00";
    const wall = Date.parse(local + "Z");
    // Round-tripping catches impossible dates such as 2026-02-30, which Date would roll over.
    if (!Number.isFinite(wall) || new Date(wall).toISOString().slice(0, 19) !== local) return [];
    // A formatter that reports the venue's local clock for any instant.
    const fmt = new Intl.DateTimeFormat("en-US", {
      timeZone: zone, hourCycle: "h23", year: "numeric", month: "2-digit",
      day: "2-digit", hour: "2-digit", minute: "2-digit", second: "2-digit"
    });
    /**
     * The venue's wall clock at instant ms, re-encoded as a "fake UTC" number
     * so it can be compared directly with `wall`.
     */
    function clock(ms) {
      const parts = Object.fromEntries(fmt.formatToParts(ms).map(p => [p.type, p.value]));
      return Date.UTC(parts.year, parts.month - 1, parts.day, parts.hour, parts.minute, parts.second);
    }
    // Probe the zone offset a day before, at and a day after the wall time. Around
    // a DST change the offsets differ, so each probe proposes a candidate instant;
    // keep only candidates whose local clock really equals the requested wall time.
    const candidates = new Set();
    for (const probe of [wall - 86400000, wall, wall + 86400000]) {
      const utc = wall - (clock(probe) - probe);
      // The length check drops instants outside the four-digit-year ISO range.
      if (clock(utc) === wall && new Date(utc).toISOString().length === 24) candidates.add(utc);
    }
    return [...candidates].sort((a, b) => a - b);
  }

  /**
   * Escape a value for an iCalendar TEXT property (RFC 5545 section 3.3.11):
   * backslashes, newlines, commas and semicolons are escaped, and other
   * control characters are removed.
   */
  function escapeText(value) {
    return value.replace(/\\/g, "\\\\").replace(/\r\n?|\n/g, "\\n")
      .replace(/[,;]/g, "\\$&").replace(/[\x00-\x08\x0b-\x1f\x7f]/g, "");
  }

  /**
   * Fold a content line so no physical line exceeds 75 octets (RFC 5545
   * section 3.1). Lengths are counted in UTF-8 bytes, and the loop walks whole
   * code points, so accented letters and emoji are never split. Each
   * continuation line starts with a single space, which counts toward its length.
   */
  function fold(line) {
    const encoder = new TextEncoder();
    let length = 0, result = "";
    for (const character of line) {
      const bytes = encoder.encode(character).length;
      if (length + bytes > 75) {
        result += "\r\n ";
        length = 1;
      }
      result += character;
      length += bytes;
    }
    return result;
  }

  /** Format epoch milliseconds as an iCalendar UTC date-time, e.g. 20261214T003000Z. */
  function stamp(ms) {
    return new Date(ms).toISOString().replace(/[-:]/g, "").replace(/\.\d{3}Z$/, "Z");
  }

  /**
   * Build the .ics text for one confirmed event.
   *
   * The checks are repeated here so the file can never be produced from an
   * unconfirmed record or a start instant the venue clock does not allow,
   * even if the page state is stale.
   *
   * @param {object} record Confirmed fields (title, date, start_time, location,
   *   optional admission_description).
   * @param {string} zone IANA zone chosen by the user for the venue.
   * @param {number} instant The chosen UTC start, one of starts(record, zone).
   * @param {boolean} checked Whether the user ticked the confirmation box.
   * @param {string} uid Stable ID for this confirmed snapshot, so repeated
   *   downloads update the same calendar event instead of duplicating it.
   * @returns {string} CRLF-separated, folded iCalendar text.
   */
  function build(record, zone, instant, checked, uid) {
    if (!checked || !starts(record, zone).includes(instant)) {
      throw new Error("Confirm the event details and choose a valid start time.");
    }
    // The zone and optional admission text travel in the description; the start
    // itself is stored in UTC. No end time or duration is invented.
    const description = "Venue time zone: " + zone +
      (record.admission_description ? "\nAdmission: " + record.admission_description : "");
    return [
      "BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//FlyerSnap//Event Review//EN",
      "BEGIN:VEVENT", "UID:" + uid, "DTSTAMP:" + stamp(Date.now()), "DTSTART:" + stamp(instant),
      "SUMMARY:" + escapeText(record.title), "LOCATION:" + escapeText(record.location),
      "DESCRIPTION:" + escapeText(description), "END:VEVENT", "END:VCALENDAR", ""
    ].map(fold).join("\r\n");
  }
  return {complete, starts, build};
})();

// Export for the Node tests; in the browser the global flyerCalendar is used.
if (typeof module !== "undefined") module.exports = flyerCalendar;

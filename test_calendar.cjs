"use strict";
const {test} = require("node:test");
const assert = require("node:assert/strict");
const {starts, build} = require("./review_ui/calendar.js");

const chicago = "America/Chicago";
const record = {title: "Café 🎻".repeat(20), date: "2026-12-13", start_time: "18:30",
  location: "Hall, Room 21; A\\B", free: "yes"};
const winter = Date.parse("2026-12-14T00:30Z");

test("UTC conversion follows the venue across dates and zones", () => {
  assert.deepEqual(starts(record, chicago), [winter]);
  assert.deepEqual(starts(record, "America/Indiana/Indianapolis"), [winter - 3600000]);
  assert.deepEqual(starts({...record, date: "2027-06-18"}, chicago), [Date.parse("2027-06-18T23:30Z")]);
  assert.deepEqual(starts(record, "Asia/Kathmandu"), [Date.parse("2026-12-13T12:45Z")]);
});

test("reject gaps and distinguish repeated times", () => {
  assert.deepEqual(starts({...record, date:"2026-03-08", start_time:"02:30"}, chicago), []);
  assert.deepEqual(starts({...record, date:"2026-11-01", start_time:"01:30"}, chicago),
    [Date.parse("2026-11-01T06:30Z"), Date.parse("2026-11-01T07:30Z")]);
});

test("block missing fields, stale starts and unconfirmed details", () => {
  for (const key of ["title", "date", "start_time", "location"]) {
    assert.throws(() => build({...record, [key]: "  "}, chicago, winter, true, "id"));
  }
  assert.throws(() => build(record, "", winter, true, "id"));
  assert.throws(() => build(record, chicago, winter, false, "id"));
  assert.throws(() => build(record, chicago, winter + 60000, true, "id"));
  assert.deepEqual(starts({...record, date:"2026-02-29"}, chicago), []);
});

test("fold UTF-8 at 75 bytes and preserve literal text", () => {
  const data = build(record, chicago, winter, true, "test-id");
  assert(data.endsWith("END:VCALENDAR\r\n"));
  assert(data.split("\r\n").every(line => Buffer.byteLength(line) <= 75));
  assert(data.replaceAll("\r\n ", "").includes("SUMMARY:" + record.title));
  assert(data.includes("LOCATION:Hall\\, Room 21\\; A\\\\B\r\n"));
  assert(data.includes("DTSTART:20261214T003000Z\r\n"));
  assert(data.includes("UID:test-id\r\n"));
  assert(!data.includes("DTEND:"));
});

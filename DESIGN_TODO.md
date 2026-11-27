# DESIGN_TODO

A terse catalogue of open tasks only. Gaps whose fix sits in glass2glass are
tracked in that repo's `design/TODO.md`, not here.

## GPU effects and device paths

- **Add an `mp-launch` device-path report.** Read the typed frame capabilities
  and negotiated caps. Report memory types, formats, frame uploads and
  downloads, and explicit stream synchronizations for every video link. Refuse
  an unsupported path instead of inserting an implicit download. Keep
  scheduling in GStreamer and glass2glass.

# Course files

One folder per course, named by course code. The folder name becomes the `course` metadata.

```
data/raw/
  CS501/
    CS501_syllabus.pdf
    lecture_01.pdf
    handout_grading.docx
  MATH402/
    ...
```

Supported: `.pdf`, `.docx`. PDF pages with little or no text are processed locally with Tesseract OCR. See the project README for setup.
For scanned tables, an optional sibling `<stem>.tables.json` contains reviewed
transcriptions. See CSE2378 pages 2 and 4. The PDF SHA-256 must match. Each
replacement starts at the literal OCR marker `start` and stops before `end`.
If the PDF changes or a marker is missing, ingestion warns and retains OCR text.
Review the original before updating any transcription or hash.

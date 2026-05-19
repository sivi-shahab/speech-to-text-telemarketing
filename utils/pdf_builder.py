import os
from io import BytesIO
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from typing import Optional, Dict, Any
from datetime import datetime


class PDFBuilder:
    """Utility class for building PDF documents from transcribed text."""

    def __init__(self, pagesize=letter):
        self.pagesize       = pagesize
        self.width, self.height = pagesize

    def create_transcription_pdf(
        self,
        transcribed_text: str,
        audio_filename:   Optional[str]         = None,
        metadata:         Optional[Dict[str, Any]] = None,
    ) -> BytesIO:
        pdf_buffer = BytesIO()
        c          = canvas.Canvas(pdf_buffer, pagesize=self.pagesize)

        c.setFont("Helvetica", 12)
        self._add_header(c, audio_filename, metadata)
        self._add_transcribed_text(c, transcribed_text)

        c.save()
        pdf_buffer.seek(0)
        return pdf_buffer

    def _add_header(
        self,
        canvas_obj:     canvas.Canvas,
        audio_filename: Optional[str]         = None,
        metadata:       Optional[Dict[str, Any]] = None,
    ):
        y = self.height - 1.0 * inch

        # Judul
        canvas_obj.setFont("Helvetica-Bold", 14)
        canvas_obj.drawString(1 * inch, y, "Transcription Report")
        y -= 0.25 * inch

        canvas_obj.setFont("Helvetica", 11)

        # Nama file audio
        fname = audio_filename or "audio"
        canvas_obj.drawString(1 * inch, y, "Audio File: %s" % fname)
        y -= 0.2 * inch

        # Tanggal
        canvas_obj.drawString(
            1 * inch, y,
            "Generated  : %s" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
        y -= 0.2 * inch

        # Metadata tambahan (dari diarization / transkripsi)
        if metadata:
            mode = metadata.get("mode", "")
            if mode:
                canvas_obj.drawString(1 * inch, y, "Mode          : %s" % mode)
                y -= 0.2 * inch

            lang = metadata.get("detected_language", "")
            if lang:
                canvas_obj.drawString(1 * inch, y, "Language      : %s" % lang)
                y -= 0.2 * inch

            spk_count = metadata.get("speaker_count")
            if spk_count is not None:
                canvas_obj.drawString(1 * inch, y, "Speakers      : %d" % spk_count)
                y -= 0.2 * inch

            proc_time = metadata.get("processing_time")
            if proc_time is not None:
                canvas_obj.drawString(
                    1 * inch, y, "Proc. Time    : %.2fs" % proc_time
                )
                y -= 0.2 * inch

        # Garis pemisah
        canvas_obj.setFont("Helvetica", 10)
        canvas_obj.drawString(1 * inch, y, "─" * 72)
        y -= 0.15 * inch

        # Simpan posisi y akhir header sebagai atribut agar _add_transcribed_text bisa pakai
        self._header_bottom_y = y

    def _add_transcribed_text(self, canvas_obj: canvas.Canvas, transcribed_text: str):
        left_margin  = 1 * inch
        right_margin = 1 * inch
        # Mulai dari bawah header, bukan posisi hardcoded
        y_position   = getattr(self, "_header_bottom_y", self.height - 1.6 * inch)
        line_height  = 0.2 * inch
        max_width    = self.width - left_margin - right_margin

        canvas_obj.setFont("Helvetica", 11)

        paragraphs = transcribed_text.split("\n")
        for paragraph in paragraphs:
            if paragraph.strip() == "":
                y_position -= line_height
                if y_position < 1 * inch:
                    self._add_new_page(canvas_obj)
                    y_position = self.height - 1 * inch
                continue

            words        = paragraph.split(" ")
            current_line = ""

            for word in words:
                if canvas_obj.stringWidth(word, "Helvetica", 11) > max_width:
                    long_word_chunks = self._split_word_to_fit(canvas_obj, word, max_width)
                else:
                    long_word_chunks = [word]

                for chunk in long_word_chunks:
                    test_line = (current_line + " " + chunk) if current_line else chunk
                    if canvas_obj.stringWidth(test_line, "Helvetica", 11) <= max_width:
                        current_line = test_line
                    else:
                        canvas_obj.drawString(left_margin, y_position, current_line)
                        y_position -= line_height
                        if y_position < 1 * inch:
                            self._add_new_page(canvas_obj)
                            y_position = self.height - 1 * inch
                        current_line = chunk

            if current_line:
                canvas_obj.drawString(left_margin, y_position, current_line)
                y_position -= line_height
                if y_position < 1 * inch:
                    self._add_new_page(canvas_obj)
                    y_position = self.height - 1 * inch

    def _split_word_to_fit(
        self, canvas_obj: canvas.Canvas, word: str, max_width: float
    ):
        chunks    = []
        start_idx = 0
        while start_idx < len(word):
            low, high, best = 1, len(word) - start_idx, 1
            while low <= high:
                mid    = (low + high) // 2
                substr = word[start_idx : start_idx + mid]
                if canvas_obj.stringWidth(substr, "Helvetica", 11) <= max_width:
                    best = mid
                    low  = mid + 1
                else:
                    high = mid - 1
            chunks.append(word[start_idx : start_idx + best])
            start_idx += best
        return chunks

    def _add_new_page(self, canvas_obj: canvas.Canvas):
        canvas_obj.showPage()
        canvas_obj.setFont("Helvetica", 11)


def create_transcription_pdf(
    transcribed_text: str,
    audio_filename:   Optional[str]         = None,
    metadata:         Optional[Dict[str, Any]] = None,
) -> BytesIO:
    """
    Convenience function untuk membuat PDF transkripsi.

    Args:
        transcribed_text : Teks hasil transkripsi
        audio_filename   : Nama file audio asli
        metadata         : Dict opsional berisi mode, speaker_count, dll

    Returns:
        BytesIO: Konten PDF
    """
    builder = PDFBuilder()
    return builder.create_transcription_pdf(transcribed_text, audio_filename, metadata)
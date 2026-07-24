"""Table extraction utilities."""

from __future__ import annotations

from typing import List

import fitz


def extract_tables(page: fitz.Page) -> List[str]:
    """Extract tables from a PDF page as formatted text blocks."""
    tables: List[str] = []
    try:
        found = page.find_tables()
        for idx, table in enumerate(found.tables):
            rows = table.extract()
            if not rows:
                continue
            formatted_rows = []
            for row in rows:
                cells = [str(cell).strip() if cell else "" for cell in row]
                formatted_rows.append(" | ".join(cells))
            tables.append(f"Table {idx + 1}:\n" + "\n".join(formatted_rows))
    except Exception:
        pass
    return tables

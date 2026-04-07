import fitz
import sys

# Set stdout to utf-8
sys.stdout = open('appendix_search.txt', 'w', encoding='utf-8')

doc = fitz.open('doc_new.pdf')
print(f'Total pages: {len(doc)}')
# Search for "Appendix" across all pages
for page_num in range(len(doc)):
    page = doc[page_num]
    text = page.get_text("text")
    if 'APPENDIX' in text.upper() or 'Appendix' in text:
        print(f'\n=== PAGE {page_num+1} (index {page_num}) HAS APPENDIX ===')
        blocks = page.get_text("blocks")
        for b in blocks:
            txt = b[4].strip()
            if txt:
                print(f'  [{b[1]:.0f}] {repr(txt[:180])}')

sys.stdout.close()

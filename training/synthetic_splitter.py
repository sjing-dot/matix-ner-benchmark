"""Experimental input-only GLiNER2 splitter. No task, schema or corpus dependency."""
import re

# Keep common lexical starts and patterns such as waw + consonant + ya + consonant.
# Short conjunctions remain ambiguous. Never discard a character.
LEXICAL_WAW = re.compile(r"و(?:ا(?:ئ|ج|د|س|ق|ح[دة]|ف|ض|ر)|[لحجث]ي[ء-ي]$|فا[ءةق]|قت|طن|ظيف|صول|صل|زن|جه|عد|رقة|لد|لادة|ضع|صف|حدة|زير|زارة|رشة|كيل|كال|هم)")
PREFIX = re.compile(r"(?:[وبلكف](?=\d)|و(?=[A-Za-z]|[ء-ي]{2})|[بلكف](?=ال[ء-ي])|ب(?=دقيق|ساعة|نصف|ربع|عشر|خمس|سبع|ثلاث|أربع|ستة|تسع|ثمان))")


def arabic_v2(text, lower=True):
    from gliner2.processing.word_splitter import WhitespaceTokenSplitter
    for word, start, end in WhitespaceTokenSplitter()(text,lower):
        if PREFIX.match(word) and not LEXICAL_WAW.match(word):
            yield word[0],start,start+1
            word,start = word[1:],start+1
        yield word,start,end

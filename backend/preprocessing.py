# backend/preprocessing.py
import re

RE_WORD = re.compile(r"[#@]?\w(?:['-]?\w){2,24}", re.UNICODE)

STOPWORDS = frozenset({
 'a','about','above','after','again','against','all','am','an','and','any','are','as','at',
 'be','because','been','before','being','below','between','both','but','by',
 'can','could','did','do','does','doing','down','during','each','few','for','from','further',
 'had','has','have','having','he','her','here','hers','herself','him','himself','his','how',
 'i','if','in','into','is','it','its','itself','just','me','more','most','my','myself',
 'no','nor','not','now','of','off','on','once','only','or','other','our','ours','ourselves','out','over','own',
 'same','she','should','so','some','such','than','that','the','their','theirs','them','themselves','then','there',
 'these','they','this','those','through','to','too','under','until','up','very',
 'was','we','were','what','when','where','which','while','who','whom','why','with','would',
 'you','your','yours','yourself','yourselves'
})

def tokenize(text: str):
    if not text:
        return []
    tokens = [m.group().lower() for m in RE_WORD.finditer(text.lower())]
    return [t for t in tokens if t not in STOPWORDS]

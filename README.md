from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag, ne_chunk

text = "Apple is looking at buying U.K. startup for $1 billion"

# Tokenize
tokens = word_tokenize(text)

# Remove stopwords
filtered = [w for w in tokens if w.lower() not in stopwords.words('english')]

# Lemmatize
lemmatizer = WordNetLemmatizer()
lemmatized = [lemmatizer.lemmatize(w) for w in filtered]

# POS Tagging
tagged = pos_tag(lemmatized)

# Named Entity Recognition
entities = ne_chunk(tagged)

print("Tokens:", tokens)
print("Filtered:", filtered)
print("Lemmatized:", lemmatized)
print("Named Entities:", entities)


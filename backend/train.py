import numpy as np
import pickle
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.utils import to_categorical

# Sample dataset (you can replace with large text file)
text = """
The Pakistani rupee (Urdu: روپیہ; ISO code: PKR; symbol: 𞱱; abbreviation:
 Re (singular) and Rs (plural)) is the official currency of the Islamic Republic
 of Pakistan. It is divided into one hundred paise (Urdu: پیسہ); however, paisa-
denominated coins have not been legal tender since 2013. The issuance of the currency 
is controlled by the State Bank of Pakistan. It was officially adopted by the Government of Pakistan in 1949. Earlier 
the coins and notes were issued and controlled by the Reserve Bank of India until 1949, when it was handed over 
to the Government and State Bank of Pakistan, by the Government and Reserve Bank of India.

In Pakistani English, large values of rupees are counted in thousands; lac (hundred thousands); crore (ten-m
illions); arab (billion); kharab (hundred billion). Numbers are still grouped in thousands

History

Rupee coin, struck in silver, used in the state of Bahawalpur before 1947.

Rupee coin, struck in gold, used in the state of Bahawalpur before 1947.

Indian rupees were stamped with Government of Pakistan to be used as legal tender in the new state 
of Pakistan in 1947.
Main article: History of the rupee
The word rūpiya is derived from the Sanskrit word rūpya, which means "wrought silver, a coin of silver",[2] 
in origin an adjective meaning "shapely", with a more specific meaning of "stamped, impressed", whence "coin". It is derived 
from the noun rūpa "shape, likeness, image". Rūpaya was used to denote the coin introduced by Sher Shah Suri during his reign from 1540 to 1545 CE.


The Pakistan (Monetary System and Reserve Bank) Order, 1947 was issued on 14 August 1947, by the Governor 

General of pre-partition British India, following the advice of an expert committee. It designated the Reserve Bank of India (
RBI) as the temporary monetary authority for both India and Pakistan until 30 September 1948. During this transitional period,
 currency notes issued by the RBI and the Government of India were to remain legal tender in Pakistan. The order also allowed these notes to bear inscriptions 
of Government of Pakistan in Urdu and English, to be circulated from 1 April 1948.[3] Like the Indian rupee, it was originally divided into 16 annas, each of 4 pice or 12 pie.

For the first seven months following partition, currency issued by the RBI and the Government of India continued to circulate in Pakistan. Modified 
RBI notes in denominations of 2, 5, 10, and 100 rupees, and 1-rupee notes from the Government of India were later introduced. The modifications involved inscribing Government of 
Pakistan in English and "Hakumat-e-Pakistan" in Urdu on the front of the notes.[3]

An early 1948 agreement between the governments of India and Pakistan resulted in an amendment to the Pakistan (Monetary System and Reserve Bank) Order, 1947, moving up the d
eadline for the RBI's role as Pakistan's monetary authority from 30 September 1948, to 30 June 1948. Concurrently, the arrangement for the RBI to supply inscribed Indian note
s to Pakistan was terminated on 30 June 1948.[3]


In January 1961, the currency was decimalised, with the rupee subdivided into 100 pice, renamed (in English) paise (singular paisa) later th
e same year. However, coins denominated in paise have not been issued since 1996.

In 1972, the newly independent Bangladesh introduced the taka originally at parity with the Pakistani rupee. Afterwards, the Pakistani
 rupee ceased to be legal tender in Bangladesh.

Coins
2
3
First Pakistani rupee coin, made of nickel, 1948.

Five paisa coin first used in 1965

1 paisa coin first used in 1972

5 paisa coin used in 1974
In 1948, coins were introduced in denominations of 1 pice, 1⁄2, 1 and 2 annas, 1⁄4, 1⁄2 and 1 rupee. 
1 pie coins were added in 1951. In 1961, coins for 1, 5 and 10 pice were issued, followed later the same year 
by 1 paisa, 5 and 10 paise coins. In 1963, 10 and 25 paise coins were introduced, followed by 2 paise the next year. Re. 1/- coins were reintroduced 
in 1979, followed by Rs. 2/- in 1998 and Rs. 5/- in 2002. 2 paise coins were last minted in 1976, with 1 paisa coins ceasing production in 1979. The 5, 10, 25 and 50 paise all ceased production in 1996. There are two variations of Rs. 2/- coins: most have clouds above the Badshahi Mosque but many don't. The Re. 1/- and Rs. 2/- coins were changed to Aluminium in 2007.[citation needed]

Paisa-denominated coins ceased to be legal tender in 2013, leaving the Re. 1/- coin as the minimum legal tende
r.[1] On 15 October 2015, the Pakistan government introduced a revised Rs. 5/- coin with a reduced size and weight 
and having a golden colour, made from a composition of copper-nickel-zinc,[citation needed] and also in 2016 a Rs. 10/- coin was introduced into circulation.[citation needed]

In 2019 the Pakistan government introduced a commemorative Rs. 50/- coin to celebrate the 550th birthday of Guru Nanak and in tribute of opening of new Gurdwara of Kartarpur, Pakistan.[4]
"""

# Tokenization
tokenizer = Tokenizer()
tokenizer.fit_on_texts([text])

total_words = len(tokenizer.word_index) + 1

# Create input sequences
input_sequences = []

for line in text.split("\n"):
    token_list = tokenizer.texts_to_sequences([line])[0]
    for i in range(1, len(token_list)):
        n_gram_sequence = token_list[:i+1]
        input_sequences.append(n_gram_sequence)

# Pad sequences
max_sequence_len = max([len(x) for x in input_sequences])
input_sequences = np.array(
    pad_sequences(input_sequences, maxlen=max_sequence_len, padding='pre')
)

# Split features and labels
X = input_sequences[:, :-1]
y = input_sequences[:, -1]
y = to_categorical(y, num_classes=total_words)

# Build Model
model = Sequential()
model.add(Embedding(total_words, 50, input_length=max_sequence_len - 1))
model.add(LSTM(100))
model.add(Dense(total_words, activation='softmax'))

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train
model.fit(X, y, epochs=200, verbose=1)

# Save Model
model.save("next_word_model.h5")

# Save Tokenizer
with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print("Model and tokenizer saved successfully!")

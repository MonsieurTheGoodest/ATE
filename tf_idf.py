from string import punctuation
import json
import inspect
from copy import deepcopy
from razdel import sentenize
from collections import namedtuple
import pandas as pd

if not hasattr(inspect, "getargspec"):
    ArgSpec = namedtuple("ArgSpec", "args varargs keywords defaults")

    def getargspec(func):
        spec = inspect.getfullargspec(func)
        return ArgSpec(spec.args, spec.varargs, spec.varkw, spec.defaults)

    inspect.getargspec = getargspec

import pymorphy2

morph = pymorphy2.MorphAnalyzer()

one_letter = "йцкнгшщзхфвпрлдчсмтб"

punctuation=punctuation+"-—”“„\n«»®‒"
end_sentence="\n"
strange_punctuation="\"\'”“„"
end_word = " /-—+"

remove = "%-+"
temp = ""

for p in punctuation:
    if p not in remove:
        temp += p

punctuation = temp

max_len = 10
top = 1000_000

class Word:
    def __init__(self, word, ind, slc, end, pos):
        self.word = word
        self.ind = ind
        self.slice = slc
        self.end = end
        self.pos = pos

    def get_slice(self):
        return (self.slice[0], self.slice[1])

class Gram:
    def __init__(self, gram, index):
        self.gram = gram
        self.index = index
        self.pos_mask = []

    def get_slice(self):
        return (self.gram[0].slice[0], self.gram[-1].slice[1])
    
    def build_pos_mask(self):
        pos_mask = []
        for word in self.gram:
            pos_mask.append(word.pos)

        self.pos_mask = tuple(pos_mask)

class TF_IDF:
    def __init__(self, jdata, n_gram):
        self.texts = jdata
        self.n_gram = n_gram            

    def division_by_words(self) -> list:
        all_words: list = []

        for line in self.texts:
            sentences = list(sentenize(line['text']))

            for sentence in sentences:
                start = sentence.start
                end = start

                word = ""

                for letter in sentence.text:
                    flag = letter in end_sentence
                    if letter in end_word or flag:
                        if len(word):
                            pos = ""

                            l = 0
                            r = len(word) - 1

                            while l < len(word) and word[l] in punctuation and word[l] != '.':
                                l += 1
                            while r >= 0 and word[r] in punctuation and word[r] != '.':
                                r -= 1

                            ind = -1

                            if l <= r:
                                for i in range(l, r + 1):
                                    if word[i] == '[':
                                        ind = i

                                        continue

                                    if ind != -1:
                                        if not word[i].isdigit():
                                            ind = -1 

                            if ind != -1:
                                r = ind - 1

                            while r >= 0 and word[r] in punctuation and word[r] != '.':
                                r -= 1                         

                            if letter not in end_word:
                                word += letter

                            cp = word[l:r+1]

                            if l > r:
                                all_words.append(Word(word, line['id'], (start, start), flag, morph.parse(cp)[0].tag))
                                word = word[:0]
                            else:
                                all_words.append(Word(word, line['id'], (start + l, start + r + 1), flag, morph.parse(cp)[0].tag))
                                word = word[:0]

                        start = end + 1
                        end = start
                    else:
                        word += letter
                        end += 1

                if len(word):
                    l = 0
                    r = len(word) - 1

                    while l < len(word) and word[l] in punctuation and word[l] != '.':
                        l += 1
                    while r >= 0 and word[r] in punctuation \
                          and not (r >= 0 and word[r] == '.' and len(word) == 2 and word[0] in one_letter):
                        r -= 1

                    ind = -1

                    if l <= r:
                        for i in range(l, r + 1):
                            if word[i] == '[':
                                ind = i

                                continue

                            if ind != -1:
                                if not word[i].isdigit():
                                    ind = -1 

                    if ind != -1:
                        r = ind - 1 

                    while r >= 0 and word[r] in punctuation and word[r] != '.':
                        r -= 1

                    cp = word[l:r+1]

                    if l > r:
                        all_words.append(Word(word, line['id'], (start, start), 1, morph.parse(cp)[0].tag))
                        word = ""
                    else:
                        all_words.append(Word(word, line['id'], (start + l, start + r + 1), 1, morph.parse(cp)[0].tag))
                        word = ""

                start = end + 1
                end = start

        return all_words

    def check_gram(self, index, temp_slc) -> tuple:
        slc = [temp_slc[0], temp_slc[1]]

        ok = True

        for i in range(slc[0],slc[1]):
            if self.texts[index]['text'][i] == ' ':
                ok = False
                break

        if ok:
            if slc[1] + 1 <= len(self.texts[index]['text']) and \
                self.texts[index]['text'][slc[1]] == '-' and \
                self.texts[index]['text'][slc[1] + 1] in end_word:

                return (slc[0], slc[1] + 1)
            
        if slc[1] + 1 <= len(self.texts[index]['text']) and \
            self.texts[index]['text'][slc[1]] == '+' and \
            self.texts[index]['text'][slc[1] + 1] == '+':

            slc[1] += 2
        
        st = []

        opened="([{<«"
        closed=")]}>»"

        for i in range(slc[0], slc[1]):
            letter = self.texts[index]['text'][i]

            if letter in opened:
               st.append(letter)

               continue

            if letter in strange_punctuation:
                if len(st) == 0:
                    if slc[0] and self.texts[index]['text'][slc[0] - 1] in strange_punctuation:
                        slc[0] -= 1
                    else:
                        st.append(letter)

                    continue

                if st[-1] not in strange_punctuation:
                    st.append(letter)
                
                st = st[:-1]

                continue

            for i in range(len(closed)):
                backet = closed[i]

                if letter == backet:
                    if len(st) == 0:
                        if slc[0] and self.texts[index]['text'][slc[0] - 1] == opened[i]:
                            slc[0] -= 1
                        else:
                            return (-1, -1)

                        continue

                    if st[-1] != opened[i]:
                        return (-1, -1)
                    
                    st = st[:-1]

                    continue

        while len(st):
            if slc[1] == len(self.texts[index]['text']):
                return (-1, -1)
            
            if st[-1] in strange_punctuation:
                
                if self.texts[index]['text'][slc[1]] not in strange_punctuation:
                    return (-1, -1)
                
                st = st[:-1]

                slc[1] += 1

                continue
            
            ind = -1
            
            for i in range(len(opened)):
                backet = opened[i]

                if st[-1] == backet:
                    ind = i

            if ind == -1:
                return (-1, -1)
            
            if self.texts[index]['text'][slc[1]] != closed[ind]:
                return (-1, -1)
            
            st = st[:-1]

            slc[1] += 1

        return (slc[0], slc[1])

    def add_gram(self, index, slc) -> bool:
        return slc[0] and slc[1] != len(self.texts[index]['text']) and \
              (self.texts[index]['text'][slc[0] - 1] == "«" and self.texts[index]['text'][slc[1]] == "»" \
               or self.texts[index]['text'][slc[0] - 1] == "\"" and self.texts[index]['text'][slc[1]] == "\"" \
                or self.texts[index]['text'][slc[0] - 1] == "\'" and self.texts[index]['text'][slc[1]] == "\'" \
                or self.texts[index]['text'][slc[0] - 1] == "“" and self.texts[index]['text'][slc[1]] == "“" \
                or self.texts[index]['text'][slc[0] - 1] == "“" and self.texts[index]['text'][slc[1]] == "”" \
                or self.texts[index]['text'][slc[0] - 1] == "„" and self.texts[index]['text'][slc[1]] == "”" \
                or self.texts[index]['text'][slc[0] - 1] == "„" and self.texts[index]['text'][slc[1]] == "“"
            )

    def calc(self, top_n):
        words: list = self.division_by_words()

        grams = []

        index = 0

        for i in range(len(words)):
            if i and words[i].ind != words[i - 1].ind:
                index += 1
            
            current_gram = []

            for j in range(i, min(len(words), i + self.n_gram)):
                if words[i].ind != words[j].ind:
                    break

                temp_word = Word(words[j].word, 
                                 words[j].ind, 
                                 words[j].slice, 
                                 words[j].end, 
                                 words[j].pos
                                )
                
                current_gram.append(temp_word) 

                if len(current_gram) == 1 and temp_word.slice[0] == temp_word.slice[1]:
                    if words[j].end:
                        break
                    continue

                slc = self.check_gram(index, (words[i].slice[0], words[j].slice[1]))

                if slc == (-1, -1):
                    if words[j].end:
                        break
                    continue

                cp = deepcopy(current_gram)

                cp[0].slice = (slc[0], cp[0].slice[1])
                cp[-1].slice = (cp[-1].slice[0], slc[1])

                grams.append(Gram(cp, words[i].ind))

                if self.add_gram(index, (slc[0], slc[1])):
                    cpcp = deepcopy(cp)

                    cpcp[0].slice = (slc[0] - 1, cpcp[0].slice[1])
                    cpcp[-1].slice = (cpcp[-1].slice[0], slc[1] + 1)

                    grams.append(Gram(cpcp, words[i].ind))
                
                if words[j].end:
                    break

        for gram in grams:
            gram.build_pos_mask()

        print("len(grams)=", len(grams))

        return grams[:min(top_n, len(grams))]
    
jdata = []

with open('train_t1_v1.jsonl', 'r', encoding='utf-8') as file:
    for line in file:
        jdata.append(json.loads(line))

tf_idf = TF_IDF(jdata, max_len)

grams = tf_idf.calc(top)

id_to_ind = {}
for i in range(len(jdata)):
    id_to_ind[jdata[i]['id']] = i

terms = {}

for i in range(len(jdata)):
    terms[jdata[i]['id']] = {}

    for slc in jdata[i]['label']:
        terms[jdata[i]['id']][tuple(slc)] = [0, slc]

cnt = 0

pos_masks = {}

for gram in grams:
    if gram.get_slice() in terms[gram.index]:
        cnt += 1

        if gram.pos_mask in pos_masks:
            pos_masks[gram.pos_mask] += 1
        else:
            pos_masks[gram.pos_mask] = 1

        terms[gram.index][gram.get_slice()][0] = 1

with open('pos.txt', 'w+', encoding='utf-8') as f:
    for key, value in pos_masks.items():
        print(*(k.POS for k in key), end='\n', file=f)

print("terms: ", cnt)

print()

not_term = 0

for id, d in terms.items():
    if not_term >= 10000:
        break

    for gram, val in d.items():
        if val[0] == 0:
            not_term += 1
            print(f"id: {id}, slc: {val[1]}, term: {jdata[id_to_ind[id]]['text'][gram[0]:gram[1]]}")

print("terms: ", cnt)
print("not_terms: ", not_term)

candidates = []

for gram in grams:
    if gram.pos_mask in pos_masks:
        candidates.append(gram)

print(f"len(candidate): {len(candidates)}")

for i in range(300, 300):
    l = candidates[i].gram[0].slice[0]
    r = candidates[i].gram[-1].slice[1]
    id = candidates[i].gram[0].ind

    print(jdata[id_to_ind[id]]['text'][l:r], end=" ")

    for pos in candidates[i].pos_mask:
        print(pos.POS, end=" ")

    print()

for gram in grams:
    if gram.get_slice() in terms[gram.index]:
        if gram.pos_mask in pos_masks and len(gram.pos_mask) == 1 and gram.pos_mask[0].POS == 'PREP':
            print(gram.index, gram.get_slice(), jdata[id_to_ind[gram.index]]['text'][gram.get_slice()[0]:gram.get_slice()[1]])

hm = 1

if hm == 0:
    pos_mask = []
    index = []
    freq = []
    gram = []
    target = []
    words = []
    left = []
    right = []

    for candidate in candidates:
        index.append(candidate.index)
        pos_mask.append(candidate.pos_mask)
        left.append(candidate.get_slice()[0])
        right.append(candidate.get_slice()[1])
        freq.append(pos_masks[candidate.pos_mask])
        gram.append(jdata[id_to_ind[candidate.index]]['text'][candidate.get_slice()[0]:candidate.get_slice()[1]])
        target.append(0)
        words.append(len(candidate.pos_mask))

        if candidate.get_slice() in terms[candidate.index]:
            target[-1] = 1

    df = pd.DataFrame({'Gram': gram,'Left': left, 'Right': right, 'PosMask': pos_mask, 'Index': index, 'Frequency': freq, 'Target': target, 'WordsAmnount': words})
    df.to_csv("csv1.csv", index=False)
else:
    jdata = []

    with open('test1_t12_v2.jsonl', 'r', encoding='utf-8') as file:
        for line in file:
            jdata.append(json.loads(line))

    tf_idf = TF_IDF(jdata, max_len)

    grams = tf_idf.calc(top)

    id_to_ind = {}
    for i in range(len(jdata)):
        id_to_ind[jdata[i]['id']] = i

    candidates = []

    for gram in grams:
        if gram.pos_mask in pos_masks:
            candidates.append(gram)

    left = []
    right = []
    pos_mask = []
    index = []
    freq = []
    gram = []
    words = []
    
    for candidate in candidates:
        index.append(candidate.index)
        pos_mask.append(candidate.pos_mask)
        left.append(candidate.get_slice()[0])
        right.append(candidate.get_slice()[1])
        freq.append(pos_masks[candidate.pos_mask])
        gram.append(jdata[id_to_ind[candidate.index]]['text'][candidate.get_slice()[0]:candidate.get_slice()[1]])
        words.append(len(candidate.pos_mask))

    df = pd.DataFrame({'Gram': gram,'Left': left, 'Right': right, 'PosMask': pos_mask, 'Index': index, 'Frequency': freq, 'WordsAmnount': words})
    df.to_csv("test.csv", index=False)

    
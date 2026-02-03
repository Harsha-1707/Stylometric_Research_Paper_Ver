import collections as coll
import math
import pickle
import string
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from matplotlib import style
from nltk.corpus import cmudict
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.metrics.pairwise import cosine_similarity
import nltk
import gradio as gr

# Ensure NLTK data is downloaded
try:
    nltk.data.find('corpora/cmudict')
except LookupError:
    nltk.download('cmudict')
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

style.use("ggplot")
cmuDictionary = None

# --- Original Helper Functions (Unchanged Logic) --- #

def slidingWindow(sequence, winSize, step=1):
    try:
        it = iter(sequence)
    except TypeError:
        raise Exception("**ERROR** sequence must be iterable.")
    sequence = sent_tokenize(sequence)
    numOfChunks = int(((len(sequence) - winSize) / step) + 1)
    l = []
    for i in range(0, numOfChunks * step, step):
        l.append(" ".join(sequence[i:i + winSize]))
    return l

def syllable_count_Manual(word):
    word = word.lower()
    count = 0
    vowels = "aeiouy"
    if word[0] in vowels:
        count += 1
    for index in range(1, len(word)):
        if word[index] in vowels and word[index - 1] not in vowels:
            count += 1
            if word.endswith("e"):
                count -= 1
    if count == 0:
        count += 1
    return count

def syllable_count(word):
    global cmuDictionary
    d = cmuDictionary
    try:
        syl = [len(list(y for y in x if y[-1].isdigit())) for x in d[word.lower()]][0]
    except:
        syl = syllable_count_Manual(word)
    return syl

def Avg_wordLength(str_text):
    str_text.translate(string.punctuation)
    tokens = word_tokenize(str_text, language='english')
    st = [",", ".", "'", "!", '"', "#", "$", "%", "&", "(", ")", "*", "+", "-", ".", "/", ":", ";", "<", "=", '>', "?",
          "@", "[", "\\", "]", "^", "_", '`', "{", "|", "}", '~', '\t', '\n']
    stop = stopwords.words('english') + st
    words = [word for word in tokens if word not in stop]
    if not words: return 0
    return np.average([len(word) for word in words])

def Avg_SentLenghtByCh(text):
    tokens = sent_tokenize(text)
    if not tokens: return 0
    return np.average([len(token) for token in tokens])

def Avg_SentLenghtByWord(text):
    tokens = sent_tokenize(text)
    if not tokens: return 0
    return np.average([len(token.split()) for token in tokens])

def Avg_Syllable_per_Word(text):
    tokens = word_tokenize(text, language='english')
    st = [",", ".", "'", "!", '"', "#", "$", "%", "&", "(", ")", "*", "+", "-", ".", "/", ":", ";", "<", "=", '>', "?",
          "@", "[", "\\", "]", "^", "_", '`', "{", "|", "}", '~', '\t', '\n']
    stop = stopwords.words('english') + st
    words = [word for word in tokens if word not in stop]
    syllabls = [syllable_count(word) for word in words]
    if not words: return 0
    return sum(syllabls) / max(1, len(words))

def CountSpecialCharacter(text):
    st = ["#", "$", "%", "&", "(", ")", "*", "+", "-", "/", "<", "=", '>',
          "@", "[", "\\", "]", "^", "_", '`', "{", "|", "}", '~', '\t', '\n']
    count = 0
    for i in text:
        if (i in st):
            count = count + 1
    return count / len(text) if len(text) > 0 else 0

def CountPuncuation(text):
    st = [",", ".", "'", "!", '"', ";", "?", ":", ";"]
    count = 0
    for i in text:
        if (i in st):
            count = count + 1
    return float(count) / float(len(text)) if len(text) > 0 else 0

def RemoveSpecialCHs(text):
    text = word_tokenize(text)
    st = [",", ".", "'", "!", '"', "#", "$", "%", "&", "(", ")", "*", "+", "-", ".", "/", ":", ";", "<", "=", '>', "?",
          "@", "[", "\\", "]", "^", "_", '`', "{", "|", "}", '~', '\t', '\n']
    words = [word for word in text if word not in st]
    return words

def CountFunctionalWords(text):
    functional_words = """a between in nor some upon
    about both including nothing somebody us
    above but inside of someone used
    after by into off something via
    all can is on such we
    although cos it once than what
    am do its one that whatever
    among down latter onto the when
    an each less opposite their where
    and either like or them whether
    another enough little our these which
    any every lots outside they while
    anybody everybody many over this who
    any one everyone me own those whoever
    anything everything more past though whom
    are few most per through whose
    around following much plenty till will
    as for must plus to with
    at from my regarding toward within
    be have near same towards without
    because he need several under worth
    before her neither she unless would
    behind him no should unlike yes
    below i nobody since until you
    beside if none so up your
    """
    functional_words = functional_words.split()
    words = RemoveSpecialCHs(text)
    count = 0
    for i in text:
        if i in functional_words:
            count += 1
    return count / len(words) if len(words) > 0 else 0

def hapaxLegemena(text):
    words = RemoveSpecialCHs(text)
    V1 = 0
    freqs = {key: 0 for key in words}
    for word in words:
        freqs[word] += 1
    for word in freqs:
        if freqs[word] == 1:
            V1 += 1
    N = len(words)
    V = float(len(set(words)))
    if (1 - (V1 / V)) == 0:
        R = 0
    else:
        R = 100 * math.log(N) / max(1, (1 - (V1 / V)))
    h = V1 / N if N > 0 else 0
    return R, h

def hapaxDisLegemena(text):
    words = RemoveSpecialCHs(text)
    count = 0
    freqs = coll.Counter()
    freqs.update(words)
    for word in freqs:
        if freqs[word] == 2:
            count += 1
    h = count / float(len(words)) if len(words) > 0 else 0
    S = count / float(len(set(words))) if len(set(words)) > 0 else 0
    return S, h

def AvgWordFrequencyClass(text):
    words = RemoveSpecialCHs(text)
    freqs = {key: 0 for key in words}
    for word in words:
        freqs[word] += 1
    if not freqs: return 0
    maximum = float(max(list(freqs.values())))
    return np.average([math.floor(math.log((maximum + 1) / (freqs[word]) + 1, 2)) for word in words])

def typeTokenRatio(text):
    words = word_tokenize(text)
    if not words: return 0
    return len(set(words)) / len(words)

def BrunetsMeasureW(text):
    words = RemoveSpecialCHs(text)
    a = 0.17
    V = float(len(set(words)))
    N = len(words)
    if N == 0: return 0
    if math.log(N) == 0: return 0
    B = (V - a) / (math.log(N))
    return B

def YulesCharacteristicK(text):
    words = RemoveSpecialCHs(text)
    N = len(words)
    if N == 0: return 0
    freqs = coll.Counter()
    freqs.update(words)
    vi = coll.Counter()
    vi.update(freqs.values())
    M = sum([(value * value) * vi[value] for key, value in freqs.items()])
    K = 10000 * (M - N) / math.pow(N, 2)
    return K

def ShannonEntropy(text):
    words = RemoveSpecialCHs(text)
    lenght = len(words)
    freqs = coll.Counter()
    freqs.update(words)
    arr = np.array(list(freqs.values()))
    distribution = 1. * arr
    distribution /= max(1, lenght)
    import scipy as sc
    H = sc.stats.entropy(distribution, base=2)
    return H

def SimpsonsIndex(text):
    words = RemoveSpecialCHs(text)
    freqs = coll.Counter()
    freqs.update(words)
    N = len(words)
    n = sum([1.0 * i * (i - 1) for i in freqs.values()])
    if N * (N - 1) == 0: return 0
    D = 1 - (n / (N * (N - 1)))
    return D

def FleschReadingEase(text, NoOfsentences):
    words = RemoveSpecialCHs(text)
    l = float(len(words))
    scount = 0
    for word in words:
        scount += syllable_count(word)
    if NoOfsentences == 0 or l == 0: return 0
    I = 206.835 - 1.015 * (l / float(NoOfsentences)) - 84.6 * (scount / float(l))
    return I

def FleschCincadeGradeLevel(text, NoOfSentences):
    words = RemoveSpecialCHs(text)
    scount = 0
    for word in words:
        scount += syllable_count(word)
    l = len(words)
    if NoOfSentences == 0 or l == 0: return 0
    F = 0.39 * (l / NoOfSentences) + 11.8 * (scount / float(l)) - 15.59
    return F

def dale_chall_readability_formula(text, NoOfSectences):
    words = RemoveSpecialCHs(text)
    difficult = 0
    adjusted = 0
    NoOfWords = len(words)
    
    pkl_path = 'dale-chall.pkl'
    if not os.path.exists(pkl_path):
         return 0
         
    with open(pkl_path, 'rb') as f:
        fimiliarWords = pickle.load(f)
        
    for word in words:
        if word not in fimiliarWords:
            difficult += 1
    
    if NoOfWords == 0: return 0
    percent = (difficult / NoOfWords) * 100
    if (percent > 5):
        adjusted = 3.6365
    D = 0.1579 * (percent) + 0.0496 * (NoOfWords / NoOfSectences) + adjusted
    return D

def GunningFoxIndex(text, NoOfSentences):
    words = RemoveSpecialCHs(text)
    NoOFWords = float(len(words))
    complexWords = 0
    for word in words:
        if (syllable_count(word) > 2):
            complexWords += 1
    if NoOfSentences == 0 or NoOFWords == 0: return 0
    G = 0.4 * ((NoOFWords / NoOfSentences) + 100 * (complexWords / NoOFWords))
    return G

# --- Enhanced Feature Extraction ---

def FeatureExtrationDF(text, winSize, step):
    global cmuDictionary
    cmuDictionary = cmudict.dict()
    chunks = slidingWindow(text, winSize, step)
    
    data = []
    for i, chunk in enumerate(chunks):
        row = {}
        row['Chunk_ID'] = i + 1
        
        # Lexical
        row['Avg_Word_Length'] = Avg_wordLength(chunk)
        row['Avg_Sent_Len_Char'] = Avg_SentLenghtByCh(chunk)
        row['Avg_Sent_Len_Word'] = Avg_SentLenghtByWord(chunk)
        row['Avg_Syllable_Word'] = Avg_Syllable_per_Word(chunk)
        row['Special_Char_Count'] = CountSpecialCharacter(chunk)
        row['Punctuation_Count'] = CountPuncuation(chunk)
        row['Functional_Words'] = CountFunctionalWords(text) # Note: Original code passes 'text' here, usually should be 'chunk'. Keeping 'text' to match original logic if it was global, but logically likely 'chunk'.
        
        # Vocab Richness
        row['TTR'] = typeTokenRatio(chunk)
        R, h = hapaxLegemena(chunk)
        row['Hapax_Legomena'] = h
        row['Honore_R'] = R
        S, h2 = hapaxDisLegemena(chunk)
        row['Dis_Legomena'] = h2
        row['Sichel_S'] = S
        row['Yule_K'] = YulesCharacteristicK(chunk)
        row['Simpson_Index'] = SimpsonsIndex(chunk)
        row['Brunet_W'] = BrunetsMeasureW(chunk)
        row['Shannon_Entropy'] = ShannonEntropy(text) # Again, original passed 'text'
        
        # Readability
        row['Flesch_Reading_Ease'] = FleschReadingEase(chunk, winSize)
        row['Flesch_Kincaid_Grade'] = FleschCincadeGradeLevel(chunk, winSize)
        row['Dale_Chall'] = dale_chall_readability_formula(chunk, winSize)
        row['Gunning_Fog'] = GunningFoxIndex(chunk, winSize)
        
        data.append(row)
        
    return pd.DataFrame(data)

# --- Processing & Viz Logic ---

def analyze_document(file, win_size, step, k):
    if file is None:
        return None, None, None, None, None, "Please upload a file."
    
    try:
        with open(file.name, 'r', encoding='utf-8') as f:
            text = f.read()
    except Exception as e:
        return None, None, None, None, None, f"Error: {e}"

    if not text.strip():
        return None, None, None, None, None, "File is empty."

    df = FeatureExtrationDF(text, int(win_size), int(step))
    
    if len(df) < 2:
        return df, None, None, None, None, "Not enough text chunks to analyze. Reduce Window Size or Step Size."

    # Prepare features for clustering (exclude ID)
    features = df.drop(columns=['Chunk_ID'])
    X = features.values
    sc = StandardScaler()
    X_scaled = sc.fit_transform(X)
    
    # K-Means
    n_samples = len(df)
    k_final = min(int(k), n_samples)
    if k_final < 2: k_final = 2
    
    kmeans = KMeans(n_clusters=k_final, n_init=10, random_state=42)
    clusters = kmeans.fit_predict(X_scaled)
    df['Cluster'] = clusters
    
    # 1. Elbow Plot
    fig_elbow = plt.figure(figsize=(8, 4))
    inertias = []
    max_k = min(10, n_samples)
    for i in range(1, max_k + 1):
        km = KMeans(n_clusters=i, n_init=10, random_state=42)
        km.fit(X_scaled)
        inertias.append(km.inertia_)
    plt.plot(range(1, max_k + 1), inertias, 'bo-')
    plt.xlabel('Number of Clusters')
    plt.ylabel('Inertia')
    plt.title('Elbow Method')
    plt.grid(True)
    plt.tight_layout()
    
    # 2. PCA Cluster Plot
    pca = PCA(n_components=2)
    components = pca.fit_transform(X_scaled)
    df['PCA1'] = components[:, 0]
    df['PCA2'] = components[:, 1]
    
    fig_pca = plt.figure(figsize=(8, 6))
    sns.scatterplot(x='PCA1', y='PCA2', hue='Cluster', data=df, palette='viridis', s=100)
    centers_pca = pca.transform(kmeans.cluster_centers_)
    plt.scatter(centers_pca[:, 0], centers_pca[:, 1], marker='X', s=200, c='red', label='Centroids')
    plt.title(f'Writing Style Clusters (K={k_final})')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    
    # 3. Style Evolution Plot (Sentence Length & Vocabulary)
    fig_evol = plt.figure(figsize=(10, 5))
    plt.plot(df['Chunk_ID'], df['Flesch_Reading_Ease'], label='Flesch Reading Ease', marker='o')
    plt.plot(df['Chunk_ID'], df['Avg_Word_Length'] * 10, label='Avg Word Len (x10)', marker='x') # Scaled for visibility
    plt.xlabel('Text Chunk (Progression)')
    plt.ylabel('Score')
    plt.title('Style Evolution Through Document')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    
    # Store global state for "Check Accuracy" hooks
    global current_X_scaled, current_labels, current_kmeans
    current_X_scaled = X_scaled
    current_labels = clusters
    current_kmeans = kmeans
    
    status_msg = f"Analysis Complete. Processed {len(df)} chunks into {k_final} clusters."
    
    return df, fig_elbow, fig_pca, fig_evol, status_msg

def check_accuracy():
    global current_X_scaled, current_labels
    if 'current_X_scaled' not in globals() or current_X_scaled is None:
        return "Run analysis first."
    
    if len(set(current_labels)) < 2:
        return "Need at least 2 clusters for accuracy metrics."
        
    sil = silhouette_score(current_X_scaled, current_labels)
    cal = calinski_harabasz_score(current_X_scaled, current_labels)
    db = davies_bouldin_score(current_X_scaled, current_labels)
    
    vis = f"""
    ### Clustering Quality Metrics
    | Metric | Score | Interpretation |
    | :--- | :--- | :--- |
    | **Silhouette Score** | **{sil:.3f}** | (Range -1 to 1). Higher is better. > 0.5 is good separation. |
    | **Calinski-Harabasz** | **{cal:.1f}** | Higher is better. |
    | **Davies-Bouldin** | **{db:.3f}** | Lower is better. |
    """
    return vis

def check_similarity():
    global current_kmeans
    if 'current_kmeans' not in globals() or current_kmeans is None:
        return None
        
    centers = current_kmeans.cluster_centers_
    if len(centers) < 2:
        return None
        
    sim_matrix = cosine_similarity(centers)
    
    fig_sim = plt.figure(figsize=(6, 5))
    sns.heatmap(sim_matrix, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Cluster Similarity (Cosine)")
    plt.xlabel("Cluster ID")
    plt.ylabel("Cluster ID")
    plt.tight_layout()
    
    return fig_sim

# --- UI Layout ---

with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue", secondary_hue="slate")) as demo:
    gr.Markdown("# 🖋️ Advanced Writing Style Classifier")
    gr.Markdown("Analyze documents using stylometric features, detect varying writing styles, and evaluate clustering quality.")
    
    with gr.Row():
        with gr.Column(scale=1, variant="panel"):
            gr.Markdown("### 1. Upload & Configure")
            file_input = gr.File(label="Upload Text File (.txt)", file_types=[".txt"])
            
            with gr.Accordion("Advanced Settings", open=True):
                win_size_in = gr.Slider(minimum=5, maximum=100, step=1, value=10, label="Window Size (Sentences)")
                step_size_in = gr.Slider(minimum=1, maximum=50, step=1, value=10, label="Step Size")
                k_clusters_in = gr.Slider(minimum=2, maximum=10, step=1, value=2, label="Target Clusters (K)")
            
            run_btn = gr.Button("🚀 Run Analysis", variant="primary", size="lg")
            status_box = gr.Textbox(label="Status", interactive=False)

        with gr.Column(scale=3):
            with gr.Tabs():
                with gr.TabItem("📊 Dashboard"):
                    with gr.Row():
                        elbow_plot = gr.Plot(label="Optimal K (Elbow Method)")
                        pca_plot = gr.Plot(label="Style Clusters (PCA)")
                    
                with gr.TabItem("📈 Style Evolution"):
                    gr.Markdown("See how writing attributes change as the story progresses.")
                    evol_plot = gr.Plot(label="Readability & Length Over Time")
                    
                with gr.TabItem("🧠 Deep Analysis"):
                    gr.Markdown("Evaluate the quality of the style separation.")
                    with gr.Row():
                        acc_btn = gr.Button("Check Accuracy / Quality")
                        sim_btn = gr.Button("Check Similarity")
                    
                    with gr.Row():
                        acc_output = gr.Markdown()
                        sim_plot = gr.Plot(label="Cluster Similarity Heatmap")
                
                with gr.TabItem("🔢 Raw Data"):
                    data_output = gr.DataFrame(label="Extracted Features")

    # Interactions
    run_btn.click(
        analyze_document,
        inputs=[file_input, win_size_in, step_size_in, k_clusters_in],
        outputs=[data_output, elbow_plot, pca_plot, evol_plot, status_box]
    )
    
    acc_btn.click(check_accuracy, outputs=acc_output)
    sim_btn.click(check_similarity, outputs=sim_plot)

if __name__ == "__main__":
    demo.launch()

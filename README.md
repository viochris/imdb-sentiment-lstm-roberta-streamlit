# 🎬 IMDB Movie Review Sentiment Analyzer: LSTM vs. RoBERTa

![Python](https://img.shields.io/badge/Python-3.9%20to%203.12-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16.2-FF6F00?logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-4.46.3-yellow)
![NLTK](https://img.shields.io/badge/NLTK-Text%20Cleaning-3776AB)
![Plotly](https://img.shields.io/badge/Plotly-Charts-3F4F75?logo=plotly&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://imdb-sentiment-lstm-roberta-app.streamlit.app/)

## 📌 Overview

This repository contains a Streamlit web application that reads English movie reviews and labels each one as **Positive** or **Negative**, together with a confidence score that shows how strongly the model leans toward its answer. What makes this version different is that you can choose between **two AI models** from the sidebar: a **Bidirectional LSTM** that is stored in this repository, and a fine-tuned **RoBERTa** transformer that is downloaded from [Hugging Face](https://huggingface.co/Silvio0/ROBERTA-IMDB-Sentiment). Because both models sit behind the same interface, you can give them the same review and compare how each of them reads it.

You can analyze a single review by typing it into a text box, or you can upload a CSV or Excel file and have every row labeled at once, with a dashboard that summarizes the result. The models run on the same machine as the app, so no paid AI service or API key is needed.

If you only need the smaller model and want a faster installation, there is also a lightweight edition at [imdb-sentiment-lstm-streamlit](https://github.com/viochris/imdb-sentiment-lstm-streamlit).

🔗 **Try it live:** [IMDB Sentiment Analyzer on Streamlit Cloud](https://imdb-sentiment-lstm-roberta-app.streamlit.app/)

> **Note:** This is an educational and portfolio project. Both models can be wrong, so their labels should not be the only basis for an important decision.

### ✨ Key Features
* 🔀 **Two models, one interface.** Switch between LSTM and RoBERTa with a radio button in the sidebar, where RoBERTa is selected by default. The rest of the page works the same way for both, so you do not have to learn two different tools. Changing the model also clears the previous batch result, which prevents results from one model being mistaken for the other.
* 📝 **Single review analysis.** Type or paste one review, click a button, and read the sentiment and confidence score within moments. A positive result appears in a green box and a negative result appears in a red box, so the outcome is clear at a glance. The analyzed text is shown above the result, which makes it easy to check what was actually judged.
* 📊 **Batch processing.** Upload a `.csv` or `.xlsx` file that has a `review` column, and the app labels every non-empty row in one run. Your other columns, such as an ID or a movie title, are kept in the output. Two new columns named `Sentiment` and `Confidence` are added next to your original data.
* 📈 **Analytics dashboard.** A donut chart shows the share of positive and negative reviews, and a histogram shows how the confidence scores are spread. Together they give a quick picture of the whole file without reading every row. Both charts are interactive, so you can hover over them to see the exact numbers.
* ⬇️ **Downloadable results.** The full processed table can be saved as a CSV file with one click. The file contains every processed row and not only the five rows shown in the preview. You can open it in Excel, Google Sheets, or any other tool to sort and filter the results.
* 🛡️ **Readable error messages.** Problems such as an unreadable file, a missing column, or a file without any valid review are explained on the page in plain language. This helps users who do not write code to understand what went wrong. They can then fix the file and try again without reading a technical traceback.

---

## 🎯 Context & Problem Statement

A star rating is easy to count, but the written part of a review is where people explain what they actually thought about a movie. Reading a few reviews is not a problem, but the work becomes slow and tiring once there are hundreds or thousands of them.

### 🧩 The Problem
1. **Written opinions are difficult to summarize.** Free text cannot be counted the way a rating can, so someone has to read each review before knowing whether the overall response is good or bad. A single review can also mix praise and complaints, which makes a quick glance unreliable. The effort grows with every review that is added.
2. **Manual labeling is slow and inconsistent.** Two readers may judge the same mixed review differently, and even one reader can apply a different standard after going through a long list. Fatigue and personal taste can both influence the decision. The result is a set of labels that is hard to compare.
3. **Different models read text differently.** A small recurrent network and a large transformer have different strengths, costs, and weaknesses. It is hard to understand this difference from a description alone. Seeing both answer the same input makes the comparison concrete.
4. **A raw model is not easy to use.** A trained neural network on its own is not helpful to someone who does not write code. That person would need to install libraries, load the model, and prepare the text correctly before getting one prediction. Without an interface, the model stays an experiment that only its developer can use.

### 💡 The Solution
1. 🤖 **Automatic labeling.** The batch mode labels an entire file with one click, which turns a long reading task into a much shorter one. You can look at the dashboard first to understand the general response. Then you can open the downloaded table and read the reviews that need more attention.
2. ⚖️ **A consistent process.** With the same selected model, every review goes through the same cleaning steps and the same decision rule. This removes differences caused by who is reading or how long they have been reading. Consistent does not mean always correct, so the known weak points are listed under System Limitations.
3. 🔀 **A choice of models.** The LSTM is the lighter option, while RoBERTa looks at the context of the whole input in a richer way. You can pick the one that fits your computer and your task. You can also run both on the same text when you want a second opinion.
4. 🖥️ **A simple web interface.** A text box, a file uploader, two charts, and a download button allow anyone to use the models from a browser. All the technical work happens behind the page. The user does not need to write or edit any code.

---

## 🥊 The Two Models

| | ⚙️ LSTM Network | 🤖 Transformers (RoBERTa) |
| :--- | :--- | :--- |
| **Where it is stored** | In the `models/` folder of this repository | On Hugging Face, downloaded at the first start |
| **How it reads text** | Word by word, in both directions | All tokens in relation to each other through attention |
| **Text preparation** | Heavy: punctuation and stopwords (except "no", "not", and "nor") are removed, and words are lemmatized | Light: only links, HTML tags, and extra spaces are removed |
| **Input limit** | First 200 words after cleaning | First 512 tokens (a token is a word or a piece of a word) |
| **Resource use** | Small and fast | Larger and slower, especially on a computer without a GPU |

### ⚙️ LSTM Network
The LSTM starts from GloVe word vectors and passes them through two Bidirectional LSTM layers, followed by one output neuron that produces a score between 0 and 1. A score of 0.5 or higher means Positive, and anything lower means Negative. It reached **88.47% accuracy** on a test set of 10,166 reviews taken from the IMDB Dataset of 50K Movie Reviews extended with 830 synthetic reviews. Because similar synthetic sentences can appear in both training and testing, this figure may be slightly optimistic.

### 🤖 RoBERTa Transformer
RoBERTa is a transformer model that was first trained on a very large amount of general text and then fine-tuned to classify movie review sentiment. It uses a mechanism called attention, which lets every part of the input be interpreted in relation to the other parts. This helps with words that change the meaning of a sentence, such as "not" or "but", because they are not removed before the model reads them. The app uses the model's own label and probability to show the result.

---

## 🧩 Tech Stack Highlights

| Layer | Tool | Role |
| :--- | :--- | :--- |
| **Interface** | Streamlit | Builds the sidebar, tabs, input widgets, and download button using only Python. It also keeps the batch result in the session state, so the table does not vanish when you click another button |
| **LSTM inference** | TensorFlow and Keras | Load the saved LSTM model and run its predictions. The Keras version is pinned to match the saved model file |
| **Transformer inference** | Hugging Face Transformers and PyTorch | Load the RoBERTa model and tokenizer through a text classification pipeline. Batch inputs are processed eight at a time |
| **Text cleaning** | `re` and NLTK | Remove noise from the text, and for the LSTM also remove stopwords (keeping negations) and lemmatize. Each model receives text in the form that suits it |
| **Data handling** | Pandas and `openpyxl` | Read CSV and Excel files, add the result columns, and export the table. Your original columns stay in place |
| **Visualization** | Plotly Express | Draws the interactive donut chart and histogram. The charts support hovering and zooming |
| **Caching** | `st.cache_resource` | Loads both models once per server process. This avoids reloading them every time the page reruns |

---

## 🖥️ How the App Works

1. **Choose a model.** Pick LSTM or RoBERTa in the sidebar. The choice applies to both the single review tab and the batch tab. RoBERTa is selected when the app opens, and you can change it at any time. Changing it clears the previous batch result, so you need to run the analysis again.
2. **Give the input.** Type one review, or upload a file with a `review` column. Rows with an empty review are removed before the analysis. The file needs to be in CSV or Excel format. Nothing is analyzed until you click the button, so you can check your input first.
3. **Clean the text.** The LSTM path expands negative contractions ("isn't" becomes "is not"), removes punctuation, numbers, and stopwords while keeping "no", "not", and "nor", and lemmatizes the words. The RoBERTa path keeps the sentence almost as written and only removes links, HTML tags, and extra spaces. The two paths are different because each model expects text in the form that it was trained on.
4. **Predict.** The selected model returns a label and a probability for each review. The app turns this into Positive or Negative with a confidence score. For the LSTM, the confidence is calculated from a single score, while RoBERTa returns the probability of its chosen label directly. In both cases the value shown is between 50% and 100%.
5. **Show the result.** A single review gets a colored result box. A file gets a preview table, a CSV download, and a dashboard. The batch result stays on the page while you download it, until you change the model or the uploaded file.

### 🔄 End to End Flowchart

```mermaid
flowchart TD
    A{"Model in sidebar"} -- "LSTM" --> B["Heavy text cleaning"]
    A -- "RoBERTa" --> C["Light text cleaning"]
    B --> D["Tokenize and pad to 200"]
    C --> E["RoBERTa tokenizer, up to 512 tokens"]
    D --> F["Bidirectional LSTM"]
    E --> G["RoBERTa classifier"]
    F --> H["Label and confidence score"]
    G --> H
    H --> I["Single: colored result box"]
    H --> J["Batch: preview, CSV download, dashboard"]
```

---

## 📷 Screenshots

### 🏡 Home Page
![Home UI](assets/home_ui.png)
*The landing page shows the model selector in the sidebar and two tabs in the main area. A short quick start guide is displayed while the text box is still empty. The guide explains the two steps needed to get a first result, so a new visitor can start right away.*

### 😊 Positive Review
![Single Positive](assets/single_positive.png)
*A favorable review is shown in a green box together with its confidence score. The analyzed text is repeated above the result. This is the simplest way to check how a particular comment is read by the selected model.*

### 😞 Negative Review
![Single Negative](assets/single_negative.png)
*An unfavorable review is shown in a red box. The difference between the two outcomes is visible at a glance. The percentage below the label shows how strongly the selected model leans toward Negative.*

### 🔀 Same Sentence, Two Models
![Negation with LSTM](assets/negation_lstm.png)
*The sentence "This movie is not good." analyzed by the LSTM. The word "not" is kept during cleaning, but the model still labels the sentence Positive with a confidence of 50.80%, which is close to a coin flip. This limitation is also listed under System Limitations.*

![Negation with RoBERTa](assets/negation_roberta.png)
*The same sentence analyzed with RoBERTa selected, which labels it Negative with a confidence of 98.74%. Compare this result with the one above to see how the two models can differ on the same input.*

### 📂 File Upload
![Batch Upload](assets/batch_upload.png)
*After a valid file is uploaded, the Analyze Entire Dataset button appears. The file has already been checked for the `review` column at this point. A file without that column is stopped before any analysis runs, so you can fix it and upload it again.*

### 📋 Batch Result
![Batch Result](assets/batch_result.png)
*The page previews the first five rows with their new Sentiment and Confidence columns. The full table can be downloaded with the button below it. The preview is meant for a quick check that the file was read correctly, while the CSV file contains every processed row.*

### 📈 Dashboard
![Batch Dashboard](assets/batch_dashboard.png)
*The donut chart shows the share of each sentiment. The histogram shows how the confidence scores are spread across the file. Both charts are interactive, so you can hover over them to see the exact values.*

---

## 🏗️ Project Structure

```text
├── app.py                               # Streamlit page: sidebar, tabs, results, dashboard, errors
├── function.py                          # Model loading, text cleaning, prediction, session state
├── requirements.txt                     # Pinned Python dependencies
├── models/
│   ├── model_sentiment_lstm.h5          # Trained Bidirectional LSTM model
│   └── IMDB_Sentiment_Tokenizer.joblib  # Tokenizer for the LSTM
├── sample_data/
│   └── sample_reviews.csv               # 20 example reviews for the batch mode
├── assets/                              # Screenshots used in this README
├── LICENSE
└── README.md
```

---

## 💻 Installation & Usage

### 📋 Prerequisites
* **Python 3.9 to 3.12.** The pinned versions of TensorFlow and PyTorch are meant for this range. If you have a newer Python, create the virtual environment with a supported version. A virtual environment also keeps these libraries separate from your other projects.
* **Enough disk space and memory.** TensorFlow, PyTorch, and the RoBERTa model are all large. An installation can take several gigabytes, so check your free space first. If the installation stops with a "No space left on device" message, free some space and run the command again.
* **An internet connection at the first start.** The app downloads the RoBERTa model from Hugging Face and two NLTK word lists. Later starts reuse the downloaded files. No account or API key is needed for these downloads.

### 🛠️ Run It Locally

#### 1. Clone the Repository
```bash
git clone https://github.com/viochris/imdb-sentiment-lstm-roberta-streamlit.git
cd imdb-sentiment-lstm-roberta-streamlit
```

#### 2. Create and Activate a Virtual Environment
```bash
python -m venv venv

# Windows
.\venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

#### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

#### 4. Run the App
Run this command from the project folder, because the LSTM files are loaded with relative paths.
```bash
streamlit run app.py
```
Then open `http://localhost:8501`. The first start takes a while because both models have to be downloaded or loaded.

### 🧭 How to Use It

**Analyzing one review:** choose a model in the sidebar, open the **📝 Single Text Input** tab, write a review in English, and click **Analyze Text**. Complete sentences with a clear opinion usually give the model more to work with. You can then switch the model in the sidebar and click the button again to compare the answers.

**Analyzing a file:** open the **📊 Batch Processing (CSV/Excel)** tab, upload your file, and click **Analyze Entire Dataset**. You can try this with `sample_data/sample_reviews.csv`, and then save the output with **Download Processed CSV**. Scroll down to the dashboard to see the overall share of positive and negative reviews.

### 📑 File Rules
* The file must have a column named exactly `review`. The name is case sensitive, so `Review` is rejected. Other columns are kept in the result. If the column is missing, the app shows an error message and does not run either model.
* Only the first sheet of an Excel file is read. Other sheets are ignored without a warning. Move your data to the first sheet before uploading. This applies only to Excel files, because a CSV file has no sheets.
* Rows with an empty review are removed. This includes cells that contain only spaces. Keep an ID column if you need to match results to your original rows. Because of this, the result can have fewer rows than the file that you uploaded.

---

## ✅ Conclusion

This project puts two different approaches to sentiment analysis into one application. The LSTM shows what a compact model with careful text preparation can do, while RoBERTa offers a transformer that reads the sentence with more of its context. Either one can be used for a single review or for a whole file, and the results should still be checked by a person when they matter. The most useful lesson is that the two models can be tried on the same input, which makes their strengths and weaknesses much easier to see than in a written description. The sections below list what works well, what does not, and what could be improved next.

---

## 💪 Strengths
* **Direct comparison.** Both models are available in the same interface. You can test one sentence on each and see where they agree or disagree. This makes their differences easy to demonstrate. This is helpful for learning, because the effect of different preprocessing and model designs can be seen on real input.
* **Preparation suited to each model.** The LSTM receives heavily cleaned text, as it did in training. RoBERTa receives nearly the original sentence. Neither model is forced to use the other's preparation. This keeps each prediction path consistent with the way its model expects to receive text.
* **Useful for more than one review.** The batch mode, dashboard, and CSV export turn a list of comments into a labeled table and a summary. The output can be used in a spreadsheet or a presentation. A user can go from a raw file to a labeled result in a few clicks, without copying reviews one at a time.
* **Simple, separated code.** The interface is in `app.py`, while loading, cleaning, and prediction are in `function.py`. This makes the project easier to read and change. For example, the layout of the page can be changed without touching the functions that run the models.

---

## ⚠️ System Limitations
* **The LSTM is unreliable on short sentences and negations.** The words "no", "not", and "nor" are kept during cleaning, but that does not guarantee that the model understands them. For example, "This movie is not good" is still labeled Positive with 50.80% confidence, and even "This movie is good" reaches only 55.34%. Treat a score near 50% as undecided, and use RoBERTa for short sentences, although it can still make mistakes.
* **Only two classes.** Neutral and mixed opinions are still forced into Positive or Negative. A review with equal praise and criticism gets one side, sometimes with high confidence. For that reason, the donut chart should be read as a split between two labels and not as a full picture of audience opinion.
* **Long reviews are cut.** The LSTM reads the first 200 words after cleaning, and RoBERTa reads the first 512 tokens. An opinion at the very end of a long review can therefore be missed. The app does not show a warning when this happens, so very long reviews are worth checking by hand if their result matters.
* **English movie reviews only.** Both models are used here for this kind of text. Results for other languages, products, or services are not reliable. The app does not detect the language or the topic, so it will still return a label for text that it was never meant to read. Such a label should simply not be trusted.
* **Confidence is not accuracy.** A high score shows that the model leans strongly toward its label. It does not guarantee that the label is correct, and scores from two different models should not be compared as if they were on the same scale. It is best used as a hint for which reviews to check first, starting with the ones closest to 50%.
* **Heavy to run.** Both models are loaded even if you only use one. This needs much more memory than the LSTM-only edition and may be too much for small free hosting. On a machine without a GPU, a large batch analyzed with RoBERTa can also take a long time. Splitting a big file into smaller parts helps in that situation.

---

## 🔮 Future Work
* **Load models only when needed.** Loading RoBERTa only after it is selected would make the start faster and use less memory. At the moment both models are loaded as soon as the app starts, even for a user who only wants the LSTM. This change would mostly help computers and hosting services with limited memory. The trade-off is that the first RoBERTa prediction would then take longer than the ones after it.
* **Compare both models in one view.** Showing the two answers side by side would save switching back and forth. The user would type a review once and see both labels and confidence scores next to each other. The same idea could be applied to batch files by adding one result column for each model. Rows where the two models disagree could then be filtered out and checked by hand.
* **Improve the LSTM on short and negated sentences.** Short reviews could be added to the training data, including pairs that differ only by a negation such as "good" and "not good". The model learned mostly from longer reviews, which may be why very short inputs receive scores close to 50%. A new model should be tested on these pairs before it replaces the current one.
* **Add explanations.** Highlighting the words that influenced a prediction would help users judge whether to trust it. This would show why a review received its label instead of only showing the final answer. It would also reveal cases where a model relied on a word that has nothing to do with the opinion. Explanations are a guide and not a proof, so they should be read with that in mind.

---

## 📄 License
This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

---
**Author:** [Silvio Christian Joe](https://www.linkedin.com/in/silvio-christian-joe)

*"Two models, one review, a clearer view."*

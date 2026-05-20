import os
import re
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


dataPath = r"C:\Users\ROG\Desktop\stage_4_data\stage_4_data\text_generation\data"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)


def cleanText(s):
    s = s.lower()
    s = re.sub(r"[^a-zA-Z?.!,']+", " ", s)
    s = s.strip()
    return s


def readData(path):
    texts = []

    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            texts.append(f.read())

    else:
        for name in os.listdir(path):
            p = os.path.join(path, name)
            if os.path.isfile(p):
                with open(p, "r", encoding="utf-8", errors="ignore") as f:
                    texts.append(f.read())

    text = " ".join(texts)
    text = cleanText(text)
    return text


text = readData(dataPath)
words = text.split()

print("total words:", len(words))

vocab = sorted(list(set(words)))
wordToIdx = {w: i for i, w in enumerate(vocab)}
idxToWord = {i: w for i, w in enumerate(vocab)}

print("vocab size:", len(vocab))

data = [wordToIdx[w] for w in words]

seqLen = 3

xData = []
yData = []

for i in range(len(data) - seqLen):
    xData.append(data[i:i + seqLen])
    yData.append(data[i + seqLen])

xData = torch.tensor(xData, dtype=torch.long)
yData = torch.tensor(yData, dtype=torch.long)

print("training samples:", len(xData))


class TextModel(nn.Module):
    def __init__(self, vocabSize, embSize, hiddenSize, modelType):
        super().__init__()

        self.embedding = nn.Embedding(vocabSize, embSize)

        if modelType == "rnn":
            self.rnn = nn.RNN(embSize, hiddenSize, batch_first=True)
        elif modelType == "lstm":
            self.rnn = nn.LSTM(embSize, hiddenSize, batch_first=True)
        elif modelType == "gru":
            self.rnn = nn.GRU(embSize, hiddenSize, batch_first=True)
        else:
            raise ValueError("modelType should be rnn, lstm, or gru")

        self.fc = nn.Linear(hiddenSize, vocabSize)

    def forward(self, x):
        x = self.embedding(x)
        out, h = self.rnn(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out


def trainModel(modelType):
    model = TextModel(
        vocabSize=len(vocab),
        embSize=64,
        hiddenSize=128,
        modelType=modelType
    ).to(device)

    lossFn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)

    batchSize = 64
    epochs = 20

    lossList = []

    for epoch in range(epochs):
        model.train()
        totalLoss = 0
        count = 0

        order = torch.randperm(len(xData))

        for i in range(0, len(xData), batchSize):
            batchIdx = order[i:i + batchSize]

            x = xData[batchIdx].to(device)
            y = yData[batchIdx].to(device)

            pred = model(x)
            loss = lossFn(pred, y)

            opt.zero_grad()
            loss.backward()
            opt.step()

            totalLoss += loss.item()
            count += 1

        avgLoss = totalLoss / count
        lossList.append(avgLoss)

        print(modelType, "epoch:", epoch + 1, "loss:", avgLoss)

    return model, lossList


def generate(model, startWords, maxLen=30):
    model.eval()

    result = cleanText(startWords).split()

    if len(result) < 3:
        return "Please give at least three starting words."

    for w in result:
        if w not in wordToIdx:
            return "Word not in vocabulary: " + w

    for i in range(maxLen):
        lastWords = result[-3:]
        x = [wordToIdx[w] for w in lastWords]
        x = torch.tensor([x], dtype=torch.long).to(device)

        with torch.no_grad():
            pred = model(x)
            prob = torch.softmax(pred, dim=1)

            nextIdx = torch.multinomial(prob[0], 1).item()
            nextWord = idxToWord[nextIdx]

        result.append(nextWord)

        if nextWord.endswith(".") or nextWord.endswith("?") or nextWord.endswith("!"):
            if len(result) > 10:
                break

    return " ".join(result)


def plotLoss(lossList, modelType):
    plt.figure()
    plt.plot(lossList)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(modelType.upper() + " Text Generation Loss")
    plt.savefig(modelType + "_generation_loss.png")
    plt.show()


modelTypes = ["rnn", "lstm", "gru"]

for modelType in modelTypes:
    print("\ntraining", modelType)

    model, lossList = trainModel(modelType)
    plotLoss(lossList, modelType)

    print("\nGenerated examples with", modelType.upper())
    print(generate(model, "what did the"))
    print(generate(model, "why did the"))
    print(generate(model, "how many people"))
    print(generate(model, "there was a"))
import os
import re
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader


trainPath = r"C:\Users\ROG\Desktop\stage_4_data\stage_4_data\text_classification\train"
testPath = r"C:\Users\ROG\Desktop\stage_4_data\stage_4_data\text_classification\test"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)


def cleanText(s):
    s = s.lower()
    s = re.sub(r"<br\s*/?>", " ", s)
    s = re.sub(r"[^a-zA-Z']+", " ", s)
    s = s.strip()
    return s


def readFiles(path):
    texts = []
    labels = []

    labelNames = sorted(os.listdir(path))
    labelNames = [x for x in labelNames if os.path.isdir(os.path.join(path, x))]
    labelToIdx = {name: i for i, name in enumerate(labelNames)}

    for label in labelNames:
        folder = os.path.join(path, label)
        files = [x for x in os.listdir(folder) if x.endswith(".txt")]

        print("reading", label, len(files))

        for name in tqdm(files, desc="reading " + label):
            filePath = os.path.join(folder, name)

            with open(filePath, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()

            text = cleanText(text)
            texts.append(text)
            labels.append(labelToIdx[label])

    return texts, labels, labelToIdx


trainTexts, trainLabels, labelToIdx = readFiles(trainPath)
testTexts, testLabels, testLabelToIdx = readFiles(testPath)

print("labels:", labelToIdx)
print("train size:", len(trainTexts))
print("test size:", len(testTexts))


wordCount = {}

for text in trainTexts:
    for w in text.split():
        wordCount[w] = wordCount.get(w, 0) + 1

vocab = ["<pad>", "<unk>"]

for w, c in wordCount.items():
    if c >= 2:
        vocab.append(w)

wordToIdx = {w: i for i, w in enumerate(vocab)}

print("vocab size:", len(vocab))


maxLen = 300


def textToIds(text):
    words = text.split()
    ids = []

    for w in words[:maxLen]:
        ids.append(wordToIdx.get(w, wordToIdx["<unk>"]))

    while len(ids) < maxLen:
        ids.append(wordToIdx["<pad>"])

    return ids


class TextDataset(Dataset):
    def __init__(self, texts, labels):
        self.x = []
        self.y = labels

        for text in texts:
            self.x.append(textToIds(text))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = torch.tensor(self.x[idx], dtype=torch.long)
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, y


trainSet = TextDataset(trainTexts, trainLabels)
testSet = TextDataset(testTexts, testLabels)

trainLoader = DataLoader(trainSet, batch_size=64, shuffle=True)
testLoader = DataLoader(testSet, batch_size=64, shuffle=False)


class ClassModel(nn.Module):
    def __init__(self, vocabSize, embSize, hiddenSize, classNum, modelType):
        super().__init__()

        self.embedding = nn.Embedding(vocabSize, embSize, padding_idx=0)
        self.drop = nn.Dropout(0.4)

        if modelType == "rnn":
            self.rnn = nn.RNN(
                embSize,
                hiddenSize,
                batch_first=True,
                bidirectional=False
            )
            outSize = hiddenSize

        elif modelType == "lstm":
            self.rnn = nn.LSTM(
                embSize,
                hiddenSize,
                batch_first=True,
                bidirectional=True
            )
            outSize = hiddenSize * 2

        elif modelType == "gru":
            self.rnn = nn.GRU(
                embSize,
                hiddenSize,
                batch_first=True,
                bidirectional=True
            )
            outSize = hiddenSize * 2

        else:
            raise ValueError("modelType should be rnn, lstm, or gru")

        self.fc = nn.Linear(outSize, classNum)

    def forward(self, x):
        mask = (x != 0).float()

        emb = self.embedding(x)
        emb = self.drop(emb)

        out, h = self.rnn(emb)

        mask = mask.unsqueeze(-1)
        out = out * mask

        out = out.sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        out = self.drop(out)
        out = self.fc(out)

        return out


def testModel(model):
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in testLoader:
            x = x.to(device)
            y = y.to(device)

            pred = model(x)
            predLabel = torch.argmax(pred, dim=1)

            correct += (predLabel == y).sum().item()
            total += y.size(0)

    return correct / total


def trainModel(modelType):
    model = ClassModel(
        vocabSize=len(vocab),
        embSize=128,
        hiddenSize=128,
        classNum=len(labelToIdx),
        modelType=modelType
    ).to(device)

    lossFn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)

    epochs = 15

    lossList = []
    accList = []
    bestAcc = 0

    for epoch in range(epochs):
        model.train()

        totalLoss = 0
        count = 0

        for x, y in trainLoader:
            x = x.to(device)
            y = y.to(device)

            pred = model(x)
            loss = lossFn(pred, y)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()

            totalLoss += loss.item()
            count += 1

        avgLoss = totalLoss / count
        acc = testModel(model)

        if acc > bestAcc:
            bestAcc = acc
            torch.save(model.state_dict(), modelType + "_best.pt")

        lossList.append(avgLoss)
        accList.append(acc)

        print(
            modelType,
            "epoch:", epoch + 1,
            "loss:", avgLoss,
            "test acc:", acc,
            "best:", bestAcc
        )

    return model, lossList, accList, bestAcc


def plotCurve(lossList, accList, modelType):
    plt.figure()
    plt.plot(lossList)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(modelType.upper() + " Classification Loss")
    plt.savefig(modelType + "_classification_loss.png")
    plt.close()

    plt.figure()
    plt.plot(accList)
    plt.xlabel("Epoch")
    plt.ylabel("Test Accuracy")
    plt.title(modelType.upper() + " Classification Accuracy")
    plt.savefig(modelType + "_classification_accuracy.png")
    plt.close()


modelTypes = ["rnn", "lstm", "gru"]

result = {}

for modelType in modelTypes:
    print("\ntraining", modelType)

    model, lossList, accList, bestAcc = trainModel(modelType)
    plotCurve(lossList, accList, modelType)

    result[modelType] = bestAcc


print("\nFinal Results")
for modelType in result:
    print(modelType.upper(), "best test accuracy:", result[modelType])
# SnowSense

Un sistema di raccomandazione per stazioni sciistiche europee. L'utente descrive in italiano cosa cerca, SnowSense capisce la richiesta, propone le tre stazioni più adatte e spiega il perché.

Il modello linguistico interpreta la frase e scrive le spiegazioni, ma **non sceglie le stazioni**: la classifica è calcolata da un motore separato, su dati reali.

- **Dati:** 372 stazioni sciistiche europee
- **Comprensione della richiesta:** DeepSeek, con tre strategie di prompting a confronto
- **Classifica:** somiglianza semantica, rete neurale e distanza geografica
- **Applicazione:** API in FastAPI e interfaccia in React

Progetto di Samuele Capoccia e Pavlo Drizd per il corso *Sistemi Intelligenti per Internet* (laurea magistrale, Università Roma Tre).

## Un esempio

> Siamo una famiglia con due bambini, partiamo da Roma, non abbiamo mai sciato e vogliamo spendere poco.

Preferenze riconosciute: livello principiante, budget basso, partenza da Roma, vacanza in famiglia.

| | Stazione | Ski pass | Piste facili | Distanza da Roma | Punteggio |
|---|---|---|---|---|---|
| 1 | Alto Sangro-Roccaraso-Rivisondoli | 41 € | 37 km | 128 km | 0,77 |
| 2 | Abetone-Val di Luce | 30 € | 14 km | 291 km | 0,77 |
| 3 | Cimone-Montecreto-Sestola-Le Polle | 35 € | 15 km | 299 km | 0,75 |

Roccaraso è la più cara delle tre, ma arriva prima perché è molto più vicina. Le distanze sono in linea d'aria.

## Come funziona

```mermaid
flowchart TD
    A["Richiesta in italiano"] --> B["Comprensione<br/>DeepSeek estrae le preferenze"]
    B -->|nessuna preferenza| C["Domanda di chiarimento"]
    B --> D["Classifica<br/>testo, rete neurale, distanza"]
    D --> E["Spiegazioni<br/>DeepSeek, sui dati delle stazioni"]
    E --> F["Esplorazione<br/>a volte una proposta diversa dal solito"]
    F --> G["Tre stazioni consigliate"]
```

### 1. Comprensione della richiesta

DeepSeek trasforma la frase in campi precisi: livello, budget, città di partenza, paese, tipo di esperienza, snowpark e sci notturno. Quello che l'utente non dice resta vuoto. Se non emerge nessuna preferenza, il sistema fa una domanda invece di tirare a indovinare.

Codice: [`backend/core/nlu.py`](backend/core/nlu.py)

### 2. Distanza

Se l'utente indica una città, il sistema ne cerca le coordinate con Nominatim (OpenStreetMap) e calcola la distanza da ogni stazione con la formula dell'emisenoverso. Le coordinate delle stazioni, assenti nel dataset originale, sono state ricavate una volta sola con Nominatim e Google Maps.

Codice: [`backend/data/geocode_resorts.py`](backend/data/geocode_resorts.py), [`scripts/fix_coordinates.py`](scripts/fix_coordinates.py)

### 3. Classifica

Il paese, se indicato, filtra le stazioni. Il punteggio finale combina poi tre segnali:

| Segnale | Cosa misura | Senza città | Con città |
|---|---|---|---|
| Somiglianza semantica | Quanto la descrizione della stazione somiglia alle preferenze | 37,5% | 15% |
| Rete neurale | Compatibilità tra preferenze e caratteristiche della stazione | 62,5% | 35% |
| Distanza | Vicinanza alla città di partenza, fino a 1500 km | – | 50% |

- La **somiglianza semantica** usa il modello multilingue [`paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) e la similarità del coseno.
- La **rete neurale** è un MLP con due strati nascosti (64 e 32 neuroni) e 22 ingressi. In assenza di valutazioni di utenti reali, è addestrata su 18.800 coppie profilo-stazione, con un punteggio assegnato da regole scritte a mano.
- I **pesi** sono stati scelti a mano: quando si conosce la partenza, la vicinanza conta di più.

Codice: [`backend/core/scoring.py`](backend/core/scoring.py), [`backend/data/build_scorer.py`](backend/data/build_scorer.py)

### 4. Spiegazioni

Per ogni stazione DeepSeek scrive tre o quattro frasi, a partire dalla richiesta dell'utente e dai dati della stazione.

Codice: [`backend/core/explainer.py`](backend/core/explainer.py)

### 5. Profilo ed esplorazione

Il browser conserva un profilo anonimo delle ricerche passate, senza account né database. Dopo le prime ricerche, una volta su cinque la terza stazione è sostituita da una di un paese diverso dal solito, per non proporre sempre le stesse zone. Il profilo non modifica il punteggio delle altre stazioni.

Codice: [`backend/core/personalization.py`](backend/core/personalization.py), [`frontend/src/lib/userProfile.ts`](frontend/src/lib/userProfile.ts)

## Confronto tra strategie di prompting

Le tre strategie sono state provate con DeepSeek (aprile 2026) su 50 richieste sintetiche, di cui si conoscono in anticipo le preferenze corrette.

| Strategia | Campi corretti | Accuratezza media per campo |
|---|---|---|
| Zero-shot: solo istruzioni | 200 su 207 | 95,9% |
| **Few-shot: istruzioni e 5 esempi** | **202 su 207** | **96,5%** |
| Chain-of-thought: ragionamento esplicito | 195 su 207 | 92,4% |

Few-shot è la strategia usata dall'applicazione. Il suo vantaggio su zero-shot è di soli due campi, quindi le due strategie si possono considerare equivalenti su questo campione. Chiedere al modello di ragionare passo per passo ha invece peggiorato il risultato.

I dettagli per campo sono in [`evaluation/nlu_report.md`](evaluation/nlu_report.md).

## Limiti

- Non ci sono ancora valutazioni di utenti reali: richieste di prova e punteggi di addestramento sono sintetici.
- La rete neurale impara dalle regole con cui sono stati creati i suoi esempi, quindi ne riproduce anche i limiti.
- La distanza è in linea d'aria e non tiene conto di strade e tempi di viaggio.
- Il dialogo si ferma a una domanda di chiarimento: non è possibile affinare la ricerca con un secondo messaggio.
- Le spiegazioni sono generate e possono contenere dettagli non presenti nei dati.

## Avvio

Servono Python 3.13, Node.js 20.19 o 22.12 (o successivi) e una chiave API di [DeepSeek](https://platform.deepseek.com).

**Backend**

```bash
git clone https://github.com/samuelecapoccia/snowsense.git
cd snowsense
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Inserire la chiave in `.env`, poi avviare il server:

```bash
uvicorn backend.main:app --port 8000
```

**Frontend**, in un secondo terminale:

```bash
cd frontend
npm install
npm run dev
```

L'applicazione è su `http://localhost:5173`, la documentazione dell'API su `http://localhost:8000/docs`. Il modello già addestrato è incluso nella repository. Al primo avvio viene scaricato il modello per la somiglianza semantica.

**Valutazione**

```bash
python evaluation/evaluate_nlu.py --recompute   # ricalcola le metriche dalle risposte salvate
python evaluation/evaluate_nlu.py               # ripete il confronto, con 150 chiamate a DeepSeek
```

## Struttura

```
backend/
  api/          endpoint dell'applicazione
  core/         comprensione, classifica, spiegazioni, esplorazione
  data/         coordinate e addestramento della rete neurale
frontend/       interfaccia React e TypeScript
data/           dataset, profili sintetici e modello addestrato
evaluation/     valutazioni e risultati
scripts/        correzione e verifica delle coordinate
```

## Dati

[European Ski Resorts](https://www.kaggle.com/datasets/thomasnibb/european-ski-resorts), pubblicato su Kaggle da thomasnibb: quote, prezzi, chilometri di piste, impianti, snowpark e sci notturno. SnowSense usa 372 delle 376 voci originali.

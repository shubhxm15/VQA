---
title: Visual Question Answering
emoji: 🔍
colorFrom: blue
colorTo: purple
sdk: gradio
app_file: app.py
---

# VQA
The project aims at multi-layered understanding of pictures to allow a multi-perspective study and hence engender a visual question answering system.

## About
Visual Question Answering uses various machine learning techniques to answer questions about images. It is a two-part process. The first part requires us to analyze a given image and find out attributes. These attributes are stored as a knowledge graph. The figure below shows how an image is passed through various modules and a knowledge graph is generated.

![knowledge_extraction](./docs/images/knowledge_extraction.png)

The second part involves creating a descriptive comprehension from the knowledge graph using basic English syntax. This can be seen in the [paragraph_generator](./modules/paragraph_generator.py) module. Using [DeepPavlov](http://docs.deeppavlov.ai/en/master/features/models/squad.html), we then run a pre-trained model to determine answers to the questions asked by users.

![question_answering](./docs/images/question_answering.png)

## Results

Here are some examples of what our system is capable of -

input|question|answer
--- | --- | ---
![picnic](./docs/images/picnic.jpg)|How many people are there?|4
![elephant](./docs/images/elephant.jpg)|Where is this image taken?|Corral
![tennis](./docs/images/tennis.jpg)|What color is the person wearing?|Orange
![frisbee](./docs/images/frisbee.jpg)|What is the man doing?|Throwing a frisbee in the air


## Structure of the project
- The **data** directory contains pre-trained models and weights;
- The **modules** directory contains files for individual detection and classification tasks;
- The **utils** directory contains utilty and helper functions.
- The **DeepRNN** directory contains scripts required for image_captioning from DeepRNN.

## Setup
**Python** 3 is required.
- Clone the repository -

`git lfs clone --recurse-submodules https://github.com/shubham1172/VQA.git`

- Install the dependencies -

`pip install -r requirements.txt`

## Usage

### Web App (React + FastAPI)

1. **Backend (FastAPI)**
```bash
pip install -r requirements.txt
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

2. **Frontend (React + TypeScript + Vite)**
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in development (proxied to FastAPI on `:8000`), or build the frontend (`npm run build`) and serve everything from FastAPI on `http://localhost:8000`.

### Free Deployment (Modal Backend + Vercel / HF Static Frontend)

1. **Deploy FastAPI + PyTorch Backend on Modal (Free Tier)**
```bash
pip install modal
modal setup
modal deploy modal_app.py
```
Modal outputs your live backend URL (`https://<user>--vqa-backend-fastapi-app.modal.run`).

2. **Deploy React Frontend on Vercel (or Hugging Face Static Space)**
- In Vercel, import the repo, set **Root Directory** to `frontend`, and set environment variable `VITE_API_BASE_URL` to your Modal URL.
- Or build locally (`VITE_API_BASE_URL=https://<user>--vqa-backend-fastapi-app.modal.run npm run build`) and upload `frontend/dist` to a free Hugging Face Static Space.

### Docker / Production Deployment

```bash
docker compose up --build
```
The multi-stage `Dockerfile` builds the React frontend (`frontend/dist`) and serves both the SPA and `/api/*` endpoints via `uvicorn backend.main:app` with health checks on `/api/health`.

### CLI Mode
`python run.py --path path/to/image`

## Reference

Image captioning : [DeepRNN/image_captioning](https://github.com/DeepRNN/image_captioning)

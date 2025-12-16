# Deployment Guide

## Option 1: Streamlit Cloud (RECOMMENDED - Easiest & Free)

### Steps:

1. **Push your code to GitHub**
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
   git push -u origin main
   ```

2. **Deploy on Streamlit Cloud**
   - Go to https://share.streamlit.io/
   - Sign in with your GitHub account
   - Click "New app"
   - Select your repository
   - Set Main file path: `app.py`
   - Click "Deploy"

3. **Your app will be live at**: `https://YOUR_APP_NAME.streamlit.app`

---

## Option 2: Vercel Deployment (Advanced - Not Recommended for Streamlit)

**Note**: Vercel is designed for static sites and serverless functions. Streamlit apps require a persistent server, so this requires a workaround.

### If you still want to use Vercel:

1. **Create a serverless wrapper** (see `vercel.json` and `api/streamlit.py`)

2. **Install Vercel CLI**:
   ```bash
   npm install -g vercel
   ```

3. **Deploy**:
   ```bash
   vercel
   ```

**However, this approach has limitations:**
- Cold starts can be slow
- May hit timeout limits
- Not ideal for ML models that need to load

---

## Option 3: Other Platforms (Better Alternatives)

### Railway (Recommended Alternative)
1. Go to https://railway.app/
2. Connect GitHub repo
3. Add Python service
4. Set start command: `streamlit run app.py --server.port $PORT`
5. Deploy

### Render
1. Go to https://render.com/
2. Create new Web Service
3. Connect GitHub repo
4. Build command: `pip install -r requirements.txt`
5. Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`

### Heroku
1. Install Heroku CLI
2. Create `Procfile` with: `web: streamlit run app.py --server.port=$PORT --server.address=0.0.0.0`
3. Deploy: `git push heroku main`

---

## Recommended: Use Streamlit Cloud (Option 1)
It's free, easy, and designed specifically for Streamlit apps!


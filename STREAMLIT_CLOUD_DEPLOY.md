# 🚀 Streamlit Cloud Deployment Guide

## Step-by-Step Instructions

### Step 1: Prepare Your GitHub Repository

1. **Initialize Git** (if not already done):
   ```bash
   git init
   ```

2. **Add all files**:
   ```bash
   git add .
   ```

3. **Commit your files**:
   ```bash
   git commit -m "Initial commit - Delhi Rain Prediction ML Project"
   ```

4. **Create a new repository on GitHub**:
   - Go to https://github.com/new
   - Name it (e.g., `delhi-rain-prediction`)
   - Don't initialize with README (you already have one)
   - Click "Create repository"

5. **Connect and push**:
   ```bash
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
   git push -u origin main
   ```

### Step 2: Deploy on Streamlit Cloud

1. **Go to Streamlit Cloud**:
   - Visit: https://share.streamlit.io/
   - Click "Sign in" and authorize with your GitHub account

2. **Create New App**:
   - Click "New app" button
   - Select your GitHub repository from the dropdown
   - Select the branch: `main`
   - **Main file path**: `app.py` (this is already filled correctly)
   - Click "Deploy"

3. **Wait for Deployment**:
   - Streamlit Cloud will automatically:
     - Install dependencies from `requirements.txt`
     - Run your app
     - Generate a public URL

4. **Your App is Live!** 🎉
   - You'll get a URL like: `https://YOUR_APP_NAME.streamlit.app`
   - Share this URL with anyone!

### Step 3: Update Your App (Optional)

Whenever you make changes:
```bash
git add .
git commit -m "Update description"
git push
```
Streamlit Cloud will automatically redeploy your app!

---

## ✅ Pre-Deployment Checklist

- [x] `app.py` exists and is the main file
- [x] `requirements.txt` has all dependencies
- [x] Dataset file (`Dehli rain prediction day wise.xls`) is in the repo
- [x] `.streamlit/config.toml` is configured
- [x] Code is pushed to GitHub

---

## 🎯 Your App Structure

```
int234ca2/
├── app.py                          ← Main Streamlit app (for deployment)
├── app2.py                         ← Standalone script (for code demo)
├── requirements.txt                ← Python dependencies
├── Dehli rain prediction day wise.xls  ← Dataset
├── .streamlit/
│   └── config.toml                 ← Streamlit configuration
├── README.md                       ← Project documentation
└── STREAMLIT_CLOUD_DEPLOY.md      ← This file
```

---

## 💡 Tips

- **Free Tier**: Streamlit Cloud offers unlimited public apps for free
- **Auto-Deploy**: Every push to main branch triggers automatic redeployment
- **Custom Domain**: You can add a custom domain in settings (optional)
- **Secrets**: Use Streamlit Cloud's secrets management for API keys (if needed later)

---

## 🆘 Troubleshooting

**Issue**: App fails to deploy
- Check that `requirements.txt` has all dependencies
- Verify `app.py` is in the root directory
- Check the logs in Streamlit Cloud dashboard

**Issue**: Dataset not found
- Make sure `Dehli rain prediction day wise.xls` is committed to GitHub
- Check the file name matches exactly (case-sensitive)

**Issue**: Dependencies error
- Verify all packages in `requirements.txt` are correct
- Check Python version compatibility

---

## 🎉 You're All Set!

Once deployed, your app will be accessible worldwide. Share the link with your teacher and classmates!


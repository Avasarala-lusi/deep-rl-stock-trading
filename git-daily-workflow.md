# Git Daily Working Flow

---

## 🚀 First Time Setup (Once only)

```bash


# Clone the repo (teammate does this once)
git clone 

# Create your own branch
git checkout main
git pull
git checkout -b dev/your-name
git push -u origin dev/your-name
```

---

## ☀️ Start of Every Work Day

```bash
# 1. Go to your branch
git checkout feature/your-name

# 2. Pull latest changes from main into your branch
git pull origin main

# 3. Start working on your files...
```

---

## 💾 During Work (Save progress regularly)

```bash
# Check what files you've changed
git status

# Stage all changes
git add .

# Or stage a specific file
git add filename.js

# Commit with a clear message
git commit -m "add login form validation"

# Keep committing as you go — small, frequent commits are good
```

---

## 📤 End of Work Day / Feature Done

```bash
# 1. Pull latest main one more time before pushing
git pull origin main

# 2. Fix any conflicts if they appear, then:
git add .
git commit -m "resolved merge conflict"

# 3. Push your branch to GitHub
git push
```

---

## 🔀 Open a Pull Request (PR) on GitHub

```
1. Go to github.com → your repo
2. Click "Compare & pull request"
3. Add a description of what you changed
4. Click "Create pull request"
5. Teammate reviews → clicks "Merge"
```

---

## 🔁 After PR is Merged — Reset and Repeat

```bash
# 1. Switch back to main
git checkout main

# 2. Pull the merged changes
git pull

# 3. Go back to your branch and sync
git checkout feature/your-name
git pull origin main

# 4. Start next task — repeat the daily flow above
```

---

## ⚠️ Conflict Happened — How to Fix

```bash
# After git pull, if conflict appears:
# Open the flagged file, you'll see:

# <<<<<<< feature/your-name
#   your version
# =======
#   teammate's version
# >>>>>>> main

# Manually edit the file to keep what's correct
# Then:
git add .
git commit -m "resolved conflict"
git push
```

---

## 🆘 Useful Commands to Know

```bash
git status                  # see what's changed
git log --oneline           # see commit history
git diff                    # see exact line changes
git stash                   # temporarily shelve changes
git stash pop               # bring stashed changes back
git branch                  # list all branches
git branch -d feature/old   # delete a branch
git remote -v               # check remote URL
```

---

## 📋 Quick Reference Summary

| When | Command |
|------|---------|
| Start of day | `git pull origin main` |
| Save progress | `git add . && git commit -m "message"` |
| End of day | `git push` |
| After PR merged | `git checkout main && git pull` |
| Conflict appeared | Fix file → `git add .` → `git commit` |
| Not ready to commit but need to pull | `git stash` → `git pull` → `git stash pop` |

## enviroment set up
# 1. Activate env
conda activate rl_02_pytorch

# 2. Install PyTorch via conda (handles CUDA properly)
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y

# 3. Install project packages via pip
pip install -r requirements.txt

# 4. Add Jupyter kernel
conda install ipykernel -y
python -m ipykernel install --user --name rl_02_pytorch --display-name "Python (rl_02_pytorch)"

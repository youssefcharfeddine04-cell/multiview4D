# MultiView4D: how to run it

Thanks for running this. It rebuilds a moving scene in 3D from 4 cameras. Everything is
automatic except the few steps below, which a script cannot do for you.

## What you need

- A PC with an **NVIDIA GPU** (12 GB of GPU memory or more is safer) and its driver installed.
- **Linux (Ubuntu)**, or **Windows with WSL** (Ubuntu inside Windows, see step 1).
- About 30 GB of free disk and a good internet connection (the models and data are ~15 GB).

## 1. Windows only, once: install WSL

1. Right-click the Start button, open **Terminal (Admin)** or **PowerShell (Admin)**.
2. Type `wsl --install` and press Enter.
3. **Restart the PC** when it says so.
4. After the restart, open **Ubuntu** from the Start menu. It asks you to choose a user name
   and password: remember the password (the script may ask for it).
5. In that Ubuntu window, type `sudo apt update && sudo apt install -y git` and press Enter.

Your normal Windows NVIDIA driver works inside WSL, nothing to install there.
On Linux, skip this step (install `git` if you don't have it).

## 2. Read the BEHAVE licence

The scene comes from the BEHAVE dataset. Read its licence:
https://virtualhumans.mpi-inf.mpg.de/behave/license.html
(research use only, don't pass the data on, blur faces in anything shown publicly).
Running the command below with `--accept-licence` means you accept it.

## 3. The one command

In Ubuntu (or your Linux terminal):

```bash
git clone https://github.com/adamB2501/multiview4D && cd multiview4D && bash run.sh --accept-licence
```

It installs everything, downloads the models and one BEHAVE recording, and runs the whole
pipeline. The first run takes a while (installation and downloads). It may ask for your
Ubuntu password once.

## 4. When it stops

- **If it finished:** send Adam the file `captures/<name>_results.zip` (the exact path is
  printed at the end). You can open `captures/<name>/export/viewer.html` in a browser to see
  the result.
- **If it stopped with an error:** send Adam the same `captures/<name>_results.zip` (it holds
  the log), or a photo/copy of the last 30 lines on screen. After a fix, run the same
  command again (without the `git clone` part: `cd multiview4D && git pull && bash run.sh --accept-licence`);
  finished steps are skipped.

If you use Claude Code: open it in the `multiview4D` folder and say "run the pipeline and fix
what breaks". The file `CLAUDE.md` tells it what to do.

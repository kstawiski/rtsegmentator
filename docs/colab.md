# Google Colab in the desktop app

The desktop app can run TotalSegmentator on a GPU in your own Google Colab account. Use it when your computer has no
suitable graphics card and you have no [compute server](compute-server.md). It works on Windows, macOS and Linux and needs no terminal. Server installations are described
in [Deployment](DEPLOYMENT.md) and do not use this page.

RTsegmentator is research software. Check every contour before you use it.

## Before the first job

Open `colab.research.google.com` in a browser with the Google account you want to use. Accept the terms if
Google asks for them, and open one notebook. Google can refuse a session to an account that has never used Colab.

A free account can get a T4 GPU for some hours, depending on how busy Colab is. A paid plan or bought compute units give
more time and faster GPUs. Google sets the prices and limits.

You need the right to send the images to Google. Ask your institution if you are not sure.

## Sign in

1. Open the Compute page and choose to sign in to Google Colab. The app gives you a Google address.
2. Sign in on Google's page. It names the "Google Auth Library", because the app uses the public sign-in of Google's own
   `colab` program. Select the Colab permission.
3. Google then shows a code. Copy it into the app. A code works once and for a few minutes.

The page with the code mentions `gcloud`. You do not need that program.

The app asks for two permissions, your e-mail address and Colab. It does not ask for Google Drive or Google Cloud. The
sign-in is stored in the app's private data folder in a file that only your user account can read. Signing out deletes
the file and withdraws the permission at Google. If the app cannot reach Google at that moment, it deletes only the file.
Then remove the access of "Google Auth Library" on the [connections page](https://myaccount.google.com/connections) of
your Google account.

## What leaves your computer

The app builds new DICOM files for the upload. Only the attributes in this table go into them.

| Attributes | In the uploaded file |
|---|---|
| Position, orientation, pixel spacing, slice thickness and slice spacing | unchanged |
| Image size, pixel coding, rescale values and the pixels | unchanged, byte for byte |
| Modality, SOP class and instance number | unchanged |
| Instance, series, study and frame of reference UIDs | replaced by random UIDs |
| Study date, study time and study ID | present and empty |

Every other attribute stays on your computer. This includes the patient's name, number, birth date, sex, age and
weight, all other dates and times, the institution, the device and its serial number, descriptions, comments, overlays
and private attributes. Uploaded files are called `000001.dcm`, `000002.dcm` and so on. The names of the job, the folder
and your computer are not sent.

The app also uploads its own program files. Google Colab downloads TotalSegmentator and its model weights from the
internet. The usage statistics of TotalSegmentator are switched off.

When a structure set comes back, the app puts the original UIDs and the patient and study attributes into it. The file
then refers to your original images, as it does after a run on your own computer.

### What cannot be removed

- **Text in the pixels.** Some images have a name or a date drawn into the picture. The app refuses a series that is
  marked as having burned-in text. Many series lack this mark, so look at the images first. Scanned documents, screenshots
  and secondary captures are the usual cases.
- **Overlays inside the pixel data.** Some older images keep an overlay, which can contain text, in the unused bits of the
  pixel data. It is sent too, because the pixel data is sent unchanged. The app does not show it.
- **Comments in compressed images.** The compressed formats have a field for a comment, which some programs fill in. It is
  sent with the pixel data.
- **The face.** A head scan shows the surface of the face, and a face can be reconstructed from it. Treat a head scan as
  identifiable.
- **Unusual anatomy.** A rare finding, an implant or an amputation can identify a person to someone who knows them.

Run such a series on your own computer.

## During a job

The app starts a session with the GPU you chose, uploads the images, installs TotalSegmentator, and runs the selected
models one after another. Each result is checked and saved as soon as its model ends. A model that fails or finds nothing
does not affect the others.

The work continues on Google's side when your connection drops or your computer sleeps for some minutes. The app
connects again and goes on with the same session. It gives up after 30 minutes without an answer while your computer is
awake.

Cancelling a job ends the session. So does the end of a job, an error or quitting the app, which can take a minute. After
a crash, the app ends the session at its next start. If the app does not come back, the session ends itself 45 minutes after the last model.
The app touches only sessions that it started, so your own notebooks are safe. You can check in Colab under
**Runtime > Manage sessions**.

## Models

Colab runs the TotalSegmentator tasks that need no licence key. Tasks with a licence key and all other models of the
[catalog](models.md) are not available there. The app accepts CT and MR series with one image per file.

## Messages

| Message | What to do |
|---|---|
| The account has reached its usage limit or has too many open sessions | Close other Colab notebooks, wait, or add compute units. |
| Google Colab has no free GPU now | Try again later, or choose another GPU on the Compute page. |
| Google Colab does not offer this GPU to this account | Choose T4. |
| Google Colab does not give this account a session | Open `colab.research.google.com`, accept the terms and open one notebook. |
| Google ended this sign-in | Sign in again. Google also ends a sign-in when you change your password or remove the permission. |
| Access to Google Colab was not granted | Sign in again and select the Colab permission. |
| Google ended the Colab session | Retry the job. Finished models are kept. |
| The series is marked as having text burned into the images | Run the series on your own computer. |

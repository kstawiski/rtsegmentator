# Public release checklist

- Keep the repository LICENSE and review upstream model/config licensing separately; a portal license does not grant model rights.
- Review every bundled label/config file for its upstream license and attribution requirements.
- Keep `data/`, DICOM, RTSTRUCT, prompts, logs, credentials, license keys, model weights, and checkpoints out of source control and container layers.
- Scan Git history as well as the working tree for secrets and medical data before creating a remote repository.
- Never publish guideline quotations. The passages belong to their publishers. Run `python plan_targets.py split` and `tests/test_quotations.py`, so that `guidelines/protocols/` holds only fingerprints.
- Keep the `GUIDELINE_QUOTES_DIR` folder out of the repository, images, offline bundles and release files. Search the Git history for quotations too: a commit made before the split still holds them.
- Generate an SBOM and vulnerability scan for each published image.
- Publish image and offline-bundle checksums and sign release artifacts.
- Document supported GPUs, minimum VRAM, tested driver versions, and model-specific resource requirements.
- Put production deployments behind authenticated TLS; the application is not a multi-tenant identity system.
- Preserve the research-use warning and model-specific clinical/domain limitations.

- Run the forbidden-content test and scan the complete Git history; a clean current tree does not clean earlier commits.
- Keep private fixture maps and artifact identifiers outside the repository. Use public or synthetic fixtures in committed tests.
- Verify model availability and geometry on the target installation. Local source checks do not establish clinical or manuscript readiness.

## Make a release

1. Set the version in `rtseg_version.py` and the files that `tests/test_release_metadata.py` compares with it. Write the section of `CHANGELOG.md`.
2. Merge to `main` and wait until all workflows have passed.
3. On GitHub, open **Actions**, **release**, **Run workflow**. Leave the branch at `main`, enter the tag, for example `v1.3.0`, and start it.

The workflow makes a draft of the release, builds and tests the apps, attaches them with `SHA256SUMS.txt` and pushes the container image with its full version number. Only then does it publish the release and move the image tags `latest` and `X.Y`. GitHub creates the tag together with the public release.

If a step fails before the publication, the release stays a draft that visitors do not see. The image with the full version number may already be public. If moving the image tags fails, the release is public, but `latest` or `X.Y` can still name the version before, and the first `X.Y` of a new series does not exist yet. The image with the full version number works. Correct the fault and start the workflow with the same tag again. Pushing the tag yourself starts the same workflow, but then the tag stays at the faulty commit.

You can also start the workflow for a public release. It builds the files again and replaces them. For an older version, choose its tag instead of `main` under **Use workflow from**, because the build scripts may have changed since. `latest` stays with the newest version.

## Sign the apps

Without certificates the workflow builds unsigned apps, and Windows and macOS warn at the first start. Windows and macOS each need their own certificate, and you can set up one without the other. Prices and conditions below are from December 2026.

The certificates belong to the GitHub environment `signing`. The workflow uses it only for a release, so a pull request, a fork or a test build cannot sign.

### Set up the environment

1. In the repository, open **Settings**, **Environments**. Choose **New environment** and name it `signing`, or open it if it is already there.
2. Under **Deployment branches and tags**, choose **Selected branches and tags**. Add the branch `main` and the tag `v*`. This rule keeps the secrets away from workflows on other branches.
3. To confirm each release yourself before it is signed, switch on **Required reviewers** and add your account.

Add each secret below under **Environment secrets** of `signing`. Do not add them to the secrets of the whole repository, which every branch can read.

| Secret | Content |
| --- | --- |
| `CERTUM_EMAIL` | E-mail address of the SimplySign account |
| `CERTUM_OTP` | Text of the QR code that sets up the SimplySign app. It starts with `otpauth://` |
| `MACOS_CERTIFICATE_P12` | "Developer ID Application" certificate with its key as a P12 file, base64 |
| `MACOS_CERTIFICATE_PASSWORD` | Password of the P12 file |
| `APPLE_ID` | E-mail address of the Apple Account in the developer program |
| `APPLE_TEAM_ID` | Team ID of the developer account |
| `APPLE_APP_PASSWORD` | App-specific password of that Apple Account |

### Windows

Use [Certum Open Source Code Signing in the Cloud](https://shop.certum.eu/open-source-code-signing-on-simplysign.html). It costs €49 for one year, or 244.77 zł with VAT in the [Polish shop](https://sklep.certum.pl/open-source-code-signing-w-chmurze.html). Certum [usually issues it in one to five days](https://www.certum.eu/en/code-signing-certificates/). It is only for individuals, and Windows shows the publisher as "Open Source Developer" with your name. Certum revokes it if you sign software that is sold.

1. Buy the version **in the Cloud** (SimplySign), not the one on a card.
2. In your Certum account, open **Data security products** and enter your data and the address of this repository. Certum asks for [a check of your identity, a utility bill and a project page that shows your part in it](https://support.certum.eu/en/code-signing-required-documents/). The automatic identity check uses the camera of your phone or computer.
3. When Certum has accepted the data, choose **Activate certificate** and keep the key in the cloud. Choose a **new SimplySign account** with an e-mail address that you use for nothing else. The secrets open every card of that account, so it must not hold a qualified signature.
4. Certum shows a QR code for the SimplySign app. Read it with an ordinary QR code reader first and keep the text, which starts with `otpauth://`. Then scan it with the SimplySign app.
5. Add `CERTUM_EMAIL` and `CERTUM_OTP` to the environment.

Certum has only programs with a window for this certificate. The workflow signs with [ssign](https://github.com/Le-Syl21/ssign), an open source program that uses the same service and does not come from Certum. Its version is fixed in `desktop.yml`. Read its changes before you raise the version. If Certum changes the service and signing fails, the release stays a draft. Delete `CERTUM_OTP` to publish an unsigned version instead.

Windows shows your name after this, but SmartScreen still warns until [enough people have installed the signed files](https://learn.microsoft.com/en-us/windows/apps/package-and-deploy/smartscreen-reputation). Buy a new certificate each year. Files signed before stay valid.

### macOS

Join the [Apple Developer Program](https://developer.apple.com/programs/enroll/) as an **Individual / Sole Proprietor**. It costs 99 USD per year. You need an Apple Account with two-factor authentication, and macOS shows your legal name as the developer.

1. Make a key and a request for the certificate. Keep the key private.

    ```bash
    openssl req -new -newkey rsa:2048 -nodes -subj "/CN=RTsegmentator" -keyout developer-id.key -out developer-id.csr
    ```

2. Open [Certificates](https://developer.apple.com/account/resources/certificates/list) in the developer account and choose the plus sign, then **Developer ID Application**. Upload `developer-id.csr` and download `developerID_application.cer`.
3. Put the certificate and the key into one file with a new password.

    ```bash
    openssl x509 -inform der -in developerID_application.cer -out developer-id.pem
    openssl pkcs12 -export -inkey developer-id.key -in developer-id.pem -out developer-id.p12 \
      -keypbe PBE-SHA1-3DES -certpbe PBE-SHA1-3DES -macalg sha1
    base64 < developer-id.p12    # the content of MACOS_CERTIFICATE_P12
    ```

4. Sign in to [account.apple.com](https://account.apple.com), open **Sign-In and Security**, **App-Specific Passwords**, and make one. Apple deletes it when you change the password of the account.
5. Find the Team ID under **Membership details** in the developer account. Add the five macOS secrets to the environment.

With the certificate alone the app is signed, but Apple has not checked it and macOS still warns. The workflow sends the app to Apple only if `APPLE_ID` is set.

### After the first signed release

The workflow has been tested with substitutes for the certificates, but not with real ones. Install the signed files on one Windows computer and one Mac. Then change the paragraphs about warnings in [Desktop app](desktop.md).

### Why not another way

- A certificate file with its password no longer exists for Windows. Since June 2023 the key [must stay in special hardware](https://cabforum.org/working-groups/code-signing/requirements/).
- [SignPath Foundation](https://signpath.org/terms.html) signs open source projects for free under its own name. It accepts only projects that many people already know, and somebody must approve each release. Ask there when RTsegmentator is better known.
- [Azure Artifact Signing](https://learn.microsoft.com/en-us/azure/artifact-signing/quickstart) costs 9.99 USD per month. It takes individuals only from the USA and Canada, and organizations also from the European Union.

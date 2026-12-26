# Your own compute server

The compute server runs the models of the desktop app on another computer, a Linux computer with an NVIDIA GPU. Several
people can use one server. The app sends it images without patient identity and gets the contours back. Users need only
the address of the server and an access key.

This page is for the person who sets up the server, such as a medical physicist or an IT colleague. You need some
practice with Linux and Docker. If you look for the RTsegmentator web portal, read [Deployment](DEPLOYMENT.md).

RTsegmentator is research software. Check every contour before you use it.

!!! warning "Who can use the server"
    Everybody who has the access key can run jobs on the server. Give it only to people you trust.

    Never open port 8090 to the internet. The connection to this port is not encrypted, so others could read the images
    and the key. Use the server inside a private network, or add [HTTPS](#https).

## What the server needs

| Part | Requirement |
|---|---|
| System | Linux on an Intel or AMD processor (x86-64) with Docker |
| GPU | NVIDIA card with at least 6 GB of memory, from the GeForce GTX 10 to the RTX 40 series or a professional card of the same generations. Cards of the RTX 50 series do not work with this image. |
| Driver | NVIDIA driver 550.54.15 or newer. The image also accepts the 535 series. `nvidia-smi` shows your version. |
| Docker and GPU | [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), installed and configured for Docker |
| Memory | 16 GB, or 32 GB for scans of about one metre |
| Free disk space | 50 GB. The image takes about 17 GB, and the weights of all models together up to 14 GB. |
| Internet | `ghcr.io` and `pkg-containers.githubusercontent.com` for the image (a download of 6 GB), `github.com` and `release-assets.githubusercontent.com` for the model weights |

[Local models](local-inference.md#where-the-limits-come-from) gives the sources for the GPU and main memory. Long scans need
more memory than short ones. The server uses one GPU, also when the computer has several.

## Start the server

First find the address of the server in your private network, for example with `ip address`. Private addresses begin with
`10.`, `192.168.` or `172.16.` to `172.31.`. The examples use `192.168.1.20`.

### With one command

```bash
docker run -d --name rtseg-compute --restart unless-stopped --init --stop-timeout 60 \
  --gpus all --shm-size 8g \
  -p 192.168.1.20:8090:8090 -v rtseg-compute:/data \
  ghcr.io/kstawiski/rtsegmentator:1.3 compute
```

The number `192.168.1.20` is the only thing to change. Docker opens the port itself, and the rules of the `ufw` firewall
do not apply to it. Do not leave out the address, because Docker then opens the port on every network of the computer.

If the computer has several GPUs, choose one with `--gpus '"device=1"'` and its number from `nvidia-smi`.

### With Docker Compose

Download [compose.compute.yaml](https://github.com/kstawiski/rtsegmentator/blob/main/compose.compute.yaml) into an empty
folder. Put the address of the server into a file `.env` in the same folder:

```text
COMPUTE_BIND=192.168.1.20
```

Then start the server:

```bash
docker compose -f compose.compute.yaml up -d
```

The container and its volume are called `rtseg-compute`, as with the single command, so all commands below work for both.

### Show the access key

The first start makes a random key and keeps it for later starts. This command shows it:

```bash
docker exec rtseg-compute rtseg-compute-key
```

You can set your own key of at least 20 characters. Add `-e RTSEG_COMPUTE_KEY=...` to the command, or put
`RTSEG_COMPUTE_KEY=...` into the file `.env`.

### Test it

```bash
curl -H "Authorization: Bearer $(docker exec rtseg-compute rtseg-compute-key)" http://192.168.1.20:8090/compute/v1
```

The answer contains `"ready":true` and the name of the GPU. If it says `"ready":false`, the text after `problem` gives the
reason. In the first minute the server is still checking the GPU. `docker logs rtseg-compute` shows the same messages.

## Connect the app

Open the Compute page of the desktop app. Enter the address of the server, for example `http://192.168.1.20:8090`, and the
access key.

The app accepts an address with `http://` only for a private network, for Tailscale and for the same computer. Every other
address needs `https://`.

The first job with a model takes longer, because the server downloads the weights of the model in up to six parts. If this
is interrupted, start the job again. The parts that are complete stay. The server runs one job at a time. Other jobs wait in
the order in which they were started.

## Use it outside the hospital network

### Private network with Tailscale

Tailscale connects computers through an encrypted private network, also from home. Install it on
the server and on the computers with the app. Then start the server with its Tailscale address, which begins with `100.`,
instead of `192.168.1.20`. The address in the app is then `http://100.x.y.z:8090` with your numbers. You need no HTTPS,
because Tailscale already encrypts the connection.

### HTTPS

A web server in front of the compute server adds HTTPS. [Caddy](https://caddyserver.com/docs/install) needs the shortest
settings. Start the compute server with `-p 127.0.0.1:8090:8090`, so that only Caddy reaches it. With Compose, leave
`COMPUTE_BIND` out. Then put these lines into the file `Caddyfile` and use your own name of the server:

```text
compute.example.org {
	reverse_proxy 127.0.0.1:8090
}
```

Caddy gets a certificate by itself if the name leads to this computer and the ports 80 and 443 are open to the internet. If
your IT department gives you a certificate, add the line `tls /path/cert.pem /path/key.pem` above `reverse_proxy`. The app
checks the certificate, so it must come from an authority that the users' computers trust.

The address in the app is then `https://compute.example.org`. A path such as `https://www.example.org/compute-server`
also works if the web server removes the path before it passes the request on.

With nginx, set `client_max_body_size 5m;`. The app sends up to 4 MB in one request, and nginx accepts only 1 MB by default.

With HTTPS on the internet, the access key is the only protection. A private network is safer.

## What the server receives and keeps

The app builds new image files for the server. They contain the pixels, the geometry and random numbers instead of the
original identifiers. The patient's name, number and dates, the institution and the names of the files stay on the user's
computer. [Google Colab](colab.md#what-leaves-your-computer) lists every attribute, because the app prepares the images in
the same way for both. [Text in the pixels, the face and unusual anatomy](colab.md#what-cannot-be-removed) cannot be
removed. Protect the server like every other computer that holds patient images.

| Data | How long it stays |
|---|---|
| Images, logs and results of a job | Until the app has collected the results or the user cancels the job. The server deletes them two hours after the last contact with the app, and at every stop or start. |
| Model weights | Until you delete the volume, or until a newer version no longer uses them |
| Access key | Until you delete it |

All of this is in the Docker volume `rtseg-compute`. The log of the container contains the start and end of each job and
the names of its models, but no images, no access key and nothing about the patient.

The server sends no images anywhere. It connects to GitHub only to download model weights. The usage statistics of
TotalSegmentator are switched off.

A user cannot see the jobs of other users. The administrator of the server can read all files on it.

## Update

Newer versions bring newer models. Each version of the image names its own weight files. It downloads the ones it does not
have yet and deletes the ones it no longer uses before the next job.

Wait until no job runs, because an update deletes the jobs. The key and the weights stay in the volume.

```bash
docker pull ghcr.io/kstawiski/rtsegmentator:1.3
docker rm -f rtseg-compute
```

Then start the server again with the same `docker run` command. With Compose, two commands do everything:

```bash
docker compose -f compose.compute.yaml pull
docker compose -f compose.compute.yaml up -d
```

The tag `1.2` gets all corrections of version 1.2. For a newer version, change the tag in the command or in
`compose.compute.yaml`, for example to `1.3`. The tag `latest` always means the newest version. `docker image prune`
removes old images.

## Change the key

This makes a new random key. All users then need the new key, and running jobs are deleted.

```bash
docker exec rtseg-compute rm /data/access-key
docker restart rtseg-compute
docker exec rtseg-compute rtseg-compute-key
```

## Remove the server

These commands delete the server, its key, all weights and the image:

```bash
docker rm -f -v rtseg-compute
docker volume rm rtseg-compute
docker image rm ghcr.io/kstawiski/rtsegmentator:1.3
```

## Licences

RTsegmentator uses the Apache License 2.0. The image is built on NVIDIA's CUDA image and contains NVIDIA software. You
receive and use that part under the
[NVIDIA Deep Learning Container License](https://developer.download.nvidia.com/licenses/NVIDIA_Deep_Learning_Container_License.pdf).
Do not use the image if you do not accept its terms. NVIDIA does not sponsor or endorse RTsegmentator. The model weights
are not part of the image. They have their own licences, listed on the page [Model downloads](model-downloads.md).

## Messages

| Message | What to do |
|---|---|
| The compute server is still starting | Wait a minute. |
| The compute server has no access to an NVIDIA GPU | Check that `nvidia-smi` works on the server. Install and configure the NVIDIA Container Toolkit, restart Docker and start the container with `--gpus`. |
| The NVIDIA driver of the compute server does not answer | Restart the container with `docker restart rtseg-compute`. If this does not help, restart the computer. |
| PyTorch cannot use the GPU of the compute server | The end of the message gives the reason. `out of memory` means that another program uses the GPU. `driver … too old` means that the driver needs an update. `no kernel image is available` means that this image does not support the card. The server tests the GPU again every minute. |
| `unsatisfied condition: cuda>=12.4` when the container starts | Update the NVIDIA driver of the server. |
| The models need at least 6 GB | Use a card with more memory. |
| The container of the compute server has too little shared memory | Start the container with `--shm-size 8g`. |
| The compute server has too little free disk space | Free some space. The server keeps 5 GB free and needs four times the size of the upload on top. |
| The compute server does not accept the access key | Show the key again and copy the whole line into the app. |
| Your compute server no longer has this job | The server was restarted, or it had no contact with the app for two hours. Retry the job. |
| The compute server does not know these models | The app is newer than the server. [Update](#update) the server. |
| The images are too large | The server accepts 8 GB for one job. Send a shorter series. |
| The compute server ran out of memory | Close other programs on the server or add memory. |
| `CUDA out of memory` in the log of a model | Another program uses the GPU, or the scan is too long for this card. |
| `RTSEG_COMPUTE_KEY needs at least 20 characters` in the log of the container | Use a longer key without spaces, or remove the setting. |
| `cannot assign requested address` when the container starts | The address after `-p` or in `COMPUTE_BIND` does not belong to this computer, or its network is not ready yet. |

If the app cannot reach the server at all, open `http://192.168.1.20:8090/healthz` with your address in a browser on the
user's computer. The answer `{"status":"ok"}` means that the network works. If there is no answer, check the address
after `-p` and ask your IT department whether a firewall blocks port 8090.

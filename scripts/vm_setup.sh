#!/usr/bin/env bash
# One-time setup of an Ubuntu 22.04/24.04 EC2 VM (t3.medium, 4 GB RAM, 30 GB disk)
# Security group inbound: 22 (SSH), 80 (app), 8080 (Jenkins)
set -euxo pipefail
sudo apt-get update
sudo apt-get install -y ca-certificates curl git python3 python3-pip python3-venv fontconfig openjdk-17-jre
# Docker
curl -fsSL https://get.docker.com | sudo sh
# Jenkins (LTS)
sudo wget -O /usr/share/keyrings/jenkins-keyring.asc https://pkg.jenkins.io/debian-stable/jenkins.io-2023.key
echo "deb [signed-by=/usr/share/keyrings/jenkins-keyring.asc] https://pkg.jenkins.io/debian-stable binary/" \
  | sudo tee /etc/apt/sources.list.d/jenkins.list
sudo apt-get update && sudo apt-get install -y jenkins
sudo usermod -aG docker jenkins
# Kaggle CLI for the jenkins user
sudo python3 -m venv /opt/kaggle && sudo /opt/kaggle/bin/pip install -U kaggle
sudo ln -sf /opt/kaggle/bin/kaggle /usr/local/bin/kaggle
# 2 GB swap so the docker build + app fit in 4 GB RAM
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
sudo systemctl restart jenkins
echo "Jenkins initial admin password:"; sudo cat /var/lib/jenkins/secrets/initialAdminPassword

#!/usr/bin/env bash
# One-time setup of an Ubuntu 24.04 EC2 VM (2 vCPU, 4 GB RAM, 30 GB disk). Safe to re-run.
# Security group inbound: 22 (SSH), 80 (app), 8080 (Jenkins)
set -euxo pipefail
sudo apt-get update
sudo apt-get install -y ca-certificates curl git python3 python3-pip python3-venv fontconfig openjdk-21-jre
# Docker
command -v docker >/dev/null || curl -fsSL https://get.docker.com | sudo sh
# Jenkins (LTS) - repository signing key rotated in Dec 2025 (fingerprint ...7198F4B714ABFC68)
sudo curl -fsSL -o /usr/share/keyrings/jenkins-keyring.asc https://pkg.jenkins.io/debian-stable/jenkins.io-2026.key
echo "deb [signed-by=/usr/share/keyrings/jenkins-keyring.asc] https://pkg.jenkins.io/debian-stable binary/" \
  | sudo tee /etc/apt/sources.list.d/jenkins.list
sudo apt-get update && sudo apt-get install -y jenkins
sudo usermod -aG docker jenkins
# Kaggle CLI for the jenkins user
[ -x /opt/kaggle/bin/kaggle ] || { sudo python3 -m venv /opt/kaggle && sudo /opt/kaggle/bin/pip install -U kaggle six; }
sudo ln -sf /opt/kaggle/bin/kaggle /usr/local/bin/kaggle
# 2 GB swap so the docker build + app + Jenkins fit in 4 GB RAM
if ! swapon --show | grep -q /swapfile; then
  sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
  grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
fi
sudo systemctl restart jenkins
echo "Setup done. Jenkins initial admin password: sudo cat /var/lib/jenkins/secrets/initialAdminPassword"

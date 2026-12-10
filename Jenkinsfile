pipeline {
  agent any
  triggers { githubPush() }
  stages {
    stage('Batch retraining and deployment') {
      steps {
        sh 'bash scripts/jenkins-build.sh'
      }
    }
  }
}

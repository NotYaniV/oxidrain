#!/bin/sh
# Download the 16 Loghub-2k logs the parity suite uses. Terms: https://github.com/logpai/loghub
set -eu
cd "$(dirname "$0")/../tests/parity/data"
printf '%s\n' Android Apache BGL Hadoop HDFS HealthApp HPC Linux Mac OpenSSH OpenStack Proxifier Spark Thunderbird Windows Zookeeper |
  xargs -P 8 -I{} curl -sSfL --retry 3 -o {}_2k.log https://raw.githubusercontent.com/logpai/loghub/master/{}/{}_2k.log

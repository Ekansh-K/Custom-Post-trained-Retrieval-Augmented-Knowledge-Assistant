#!/usr/bin/env bash
# Retry EC2 start every 10 minutes. After g6e capacity fails, switch the
# stopped instance to g6.2xlarge (L4 24GB, 32GB RAM). Same EBS disk.
# Stdout is only DONE/FAILED.
set -euo pipefail

ID="${INSTANCE_ID:-i-0d8fe96d89c9bd20d}"
REGION="${AWS_REGION:-us-east-1}"
AWS="${AWS_BIN:-/home/muthibazz69/.local/bin/aws}"
SLEEP_SEC="${RETRY_SECONDS:-600}"
PRIMARY="${PRIMARY_TYPE:-g6e.xlarge}"
FALLBACK="${FALLBACK_TYPE:-g6.xlarge}"
DIR="${WATCH_DIR:-$HOME/.grok/long-running-background-tasks}"
mkdir -p "$DIR"
LOG="$DIR/retry_start_${ID}.log"

state_of() {
  "$AWS" ec2 describe-instances --instance-ids "$ID" --region "$REGION" \
    --query 'Reservations[0].Instances[0].State.Name' --output text 2>>"$LOG"
}

ip_of() {
  "$AWS" ec2 describe-instances --instance-ids "$ID" --region "$REGION" \
    --query 'Reservations[0].Instances[0].PublicIpAddress' --output text 2>>"$LOG"
}

type_of() {
  "$AWS" ec2 describe-instances --instance-ids "$ID" --region "$REGION" \
    --query 'Reservations[0].Instances[0].InstanceType' --output text 2>>"$LOG"
}

echo "$(date -u +%FT%TZ) retry-start begin id=$ID primary=$PRIMARY fallback=$FALLBACK" >>"$LOG"

while true; do
  state="$(state_of || true)"
  itype="$(type_of || true)"
  echo "$(date -u +%FT%TZ) state=$state type=$itype" >>"$LOG"
  case "$state" in
    running)
      ip="$(ip_of)"
      echo "DONE: $ID running type=${itype} ip=${ip}"
      exit 0
      ;;
    pending|stopping)
      sleep 30
      continue
      ;;
    "")
      echo "FAILED: could not describe $ID (empty state). See $LOG"
      exit 1
      ;;
  esac

  out="$("$AWS" ec2 start-instances --instance-ids "$ID" --region "$REGION" 2>&1)" || true
  echo "$(date -u +%FT%TZ) start-instances type=$itype: $out" >>"$LOG"
  if echo "$out" | grep -qi 'InsufficientInstanceCapacity\|InsufficientCapacity\|InsufficientFreeAddresses'; then
    if [ "$itype" = "$PRIMARY" ] && [ "$state" = "stopped" ]; then
      echo "$(date -u +%FT%TZ) switching $PRIMARY -> $FALLBACK" >>"$LOG"
      mod="$("$AWS" ec2 modify-instance-attribute --instance-id "$ID" --region "$REGION" \
        --instance-type "{\"Value\": \"$FALLBACK\"}" 2>&1)" || true
      echo "$(date -u +%FT%TZ) modify-instance-type: $mod" >>"$LOG"
      sleep 5
      continue
    fi
    sleep "$SLEEP_SEC"
    continue
  fi
  if echo "$out" | grep -qi 'expired\|Unauthorized\|AuthFailure\|InvalidClientToken\|ExpiredToken'; then
    echo "FAILED: AWS auth error starting $ID"
    exit 1
  fi
  if echo "$out" | grep -qi 'IncorrectInstanceState'; then
    sleep 30
    continue
  fi
  if echo "$out" | grep -qi 'CurrentState'; then
    if "$AWS" ec2 wait instance-running --instance-ids "$ID" --region "$REGION" 2>>"$LOG"; then
      ip="$(ip_of)"
      itype="$(type_of)"
      echo "DONE: $ID running type=${itype} ip=${ip}"
      exit 0
    fi
  fi
  sleep "$SLEEP_SEC"
done

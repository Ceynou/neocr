#!/usr/bin/env bash

if [ -z "$1" ]; then
    echo "Usage: $0 <path_to_proto_files>"
    exit 1
fi

PROTO_PATH="$1"

mkdir -p neocr/lens_protos
protoc "--proto_path=$PROTO_PATH" --python_out=neocr/lens_protos $PROTO_PATH/*.proto
sed -i '' "s/import \(.*_pb2\) as \(.*\)/from . import \1 as \2/" neocr/lens_protos/*

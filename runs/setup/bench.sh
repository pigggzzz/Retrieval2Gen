cd /root/projects/Retrieval2Gen
hf=Qwen/Qwen3-Embedding-0.6B/resolve/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3/model.safetensors
wheel=packages/82/2e/71128f4d8235d7d82560f0c9ab305f26880a2122e4402f464dff7aae14f1/uv-0.14.0-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
measure(){
 name=$1; url=$2; shift 2
 file=runs/setup/$name.test
 curl -fsSL --connect-timeout 8 --max-time 35 --range 0-4194303 --max-filesize 20000000 "$@" -o "$file" -w "$name %{http_code} %{size_download} %{speed_download} %{time_total}\n" "https://$url" && head -c 4194304 "$file" | sha256sum | sed "s/-/$name/"
}
for t in pip hf; do
 if [ "$t" = pip ]; then a=files.pythonhosted.org/$wheel; b=mirrors.aliyun.com/pypi/$wheel; else a=huggingface.co/$hf; b=hf-mirror.com/$hf; fi
 measure $t-direct $a --noproxy '*' &
 measure $t-mirror $b --noproxy '*' &
 measure $t-proxy $a &
 wait
done

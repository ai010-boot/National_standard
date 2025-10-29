#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
video_quality_batch_auto_cn.py
自动登录 -> 拉取设备列表 -> 生成 stream_list.txt -> 批量采样检测 -> 输出 HTML + JSON + Excel（中文）
适配：你的平台 http://36.134.135.65:88
"""

import os
import sys
import time
import json
import argparse
import shlex
import subprocess
import re
from typing import List, Dict, Optional

import requests
import cv2
import numpy as np
import pandas as pd
from jinja2 import Template
from tqdm import tqdm

# ---------------- 配置 ----------------
# 尝试多种可能的ffmpeg路径
FFMPEG_PATHS = [
    r"D:\ffmpeg-8.0-essentials_build\bin\ffmpeg.exe",  # 配置路径
    r"ffmpeg.exe",  # 当前目录
    r"C:\ffmpeg\bin\ffmpeg.exe",  # 常见安装路径
    r"D:\ffmpeg\bin\ffmpeg.exe"   # 常见安装路径
]

# 自动检测有效的ffmpeg路径
FFMPEG_EXE = None
for path in FFMPEG_PATHS:
    if os.path.exists(path):
        FFMPEG_EXE = path
        break

# 如果找不到，使用默认值并提示用户
if FFMPEG_EXE is None:
    FFMPEG_EXE = FFMPEG_PATHS[0]  # 使用第一个路径作为默认值
    print(f"⚠️ 警告: 未找到ffmpeg可执行文件，请确保它位于以下路径之一:\n{', '.join(FFMPEG_PATHS)}")
WORK_DIR = "work"
STREAM_LIST_FILE = "stream_list.txt"
REPORT_HTML = "video_report_auto_cn.html"
REPORT_JSON = "video_report_auto_cn.json"
REPORT_EXCEL = "video_report_auto_cn.xlsx"

# 采样配置
SAMPLE_RATE = 1             # 每秒采样帧数（fps）默认 1

# OCR配置
USE_OCR_TIME_DETECTION = True  # 是否使用OCR时间检测
OCR_AVAILABLE = False         # OCR库是否可用

# 双通道卡顿检测参数
# OCR时间检测参数（主要通道）
TIME_REGION = (0, 0, 300, 80)  # 扩大区域以适应不同分辨率的监控画面
FREEZE_FRAMES_THRESH = 10      # 连续相同时间帧阈值，调整为10帧（约3秒）以减少误报
JUMP_TIME_THRESH = 2           # 时间跳变阈值（秒），调整为2秒更符合监控场景

# 离线设备处理配置
SKIP_OFFLINE_DEVICES = True  # 是否跳过明确离线的设备
QUICK_OFFLINE_CHECK = True  # 是否启用快速离线检测
QUICK_CHECK_TIMEOUT = 2.0  # 快速检测超时时间（秒）
OFFLINE_KEYWORDS = ["connection refused", "connection reset", "no connection", "cannot connect"]  # 离线关键词
FOUR_OH_FOUR_OFFLINE = True  # 将404错误视为离线状态
PARALLEL_PROCESSING = True  # 是否启用并行处理
MAX_WORKERS = 4  # 并行处理的最大工作线程数，建议根据CPU核心数调整

# 创建工作目录
os.makedirs(WORK_DIR, exist_ok=True)

# 尝试导入OCR库，如不可用则自动降级
try:
    import easyocr
    OCR_AVAILABLE = True
    print("✅ 已启用OCR时间检测")
except ImportError:
    print("⚠️ 未安装easyocr，将使用帧差检测模式")
    USE_OCR_TIME_DETECTION = False

# ---------------- 工具函数 ----------------
def ws_to_http(url: str) -> str:
    if url.startswith("ws://"):
        return "http://" + url[len("ws://"):]
    if url.startswith("wss://"):
        return "https://" + url[len("wss://"):]
    return url

def shell_run(cmd: str, timeout: int = 60) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(shlex.split(cmd), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        return e

# ---------------- 登录并提取 accessToken ----------------
def login_get_token(session: requests.Session, login_api: str, timeout: int = 10) -> Optional[str]:
    """
    尝试多种登录方式：
    1. 从URL中提取username和password，使用POST方法登录
    2. 如果POST失败，回退到GET方法
    返回 token 字符串或 None
    """
    print(f"→ 尝试登录： {login_api}")
    
    # 配置更像浏览器的请求头
    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
        'Accept': 'application/json, text/plain, */*',
        'Accept-Language': 'zh-CN,zh;q=0.9',
        'Content-Type': 'application/json',
        'Origin': login_api.split('/api')[0] if '/api' in login_api else '',
        'Referer': login_api.split('/api')[0] if '/api' in login_api else '',
        'X-Requested-With': 'XMLHttpRequest'
    })
    
    # 尝试从URL中提取用户名和密码
    username = None
    password = None
    try:
        # 从URL的查询参数中提取
        from urllib.parse import urlparse, parse_qs
        parsed_url = urlparse(login_api)
        query_params = parse_qs(parsed_url.query)
        if 'username' in query_params:
            username = query_params['username'][0]
        if 'password' in query_params:
            password = query_params['password'][0]
        
        print(f"📋 从URL中提取到：username={username}, password={'****' if password else None}")
    except Exception as e:
        print(f"⚠️ 从URL提取参数失败: {e}")
    
    # 方法1: 尝试POST登录（更常见的认证方式）
    if username and password:
        try:
            login_data = {"username": username, "password": password}
            print(f"🔄 尝试POST登录，数据: {login_data}")
            resp = session.post(login_api, json=login_data, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            print(f"🟢 POST登录接口返回（前9999字符）:\n{json.dumps(data, ensure_ascii=False)[:9999]}...")
            
            # 打印响应头，查看是否有set-cookie
            print("📡 登录响应头信息:")
            for key, value in resp.headers.items():
                print(f"   - {key}: {value}")
            
            # 获取错误码和消息
            code = data.get("code")
            msg = data.get("msg", "")
            
            # 检查登录是否成功（大多数API使用0表示成功，但有些可能使用1）
            if code in [0, 1] and data.get("data") and data["data"].get("accessToken"):
                token = data["data"]["accessToken"]
                session.headers.update({"Authorization": f"Bearer {token}"})
                print("✅ POST登录成功提取 token，将在后续请求中使用。")
                # 显示cookie信息
                if session.cookies:
                    print(f"🍪 登录后获取到的Cookies: {dict(session.cookies)}")
                return token
        except Exception as e:
            print(f"⚠️ POST登录失败: {e}")
    
    # 方法2: 回退到GET登录
    try:
        resp = session.get(login_api, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        print(f"🟢 GET登录接口返回（前9999字符）:\n{json.dumps(data, ensure_ascii=False)[:9999]}...")

        # 打印响应头，查看是否有set-cookie
        print("📡 登录响应头信息:")
        for key, value in resp.headers.items():
            print(f"   - {key}: {value}")
        
        # 获取错误码和消息
        code = data.get("code")
        msg = data.get("msg", "")
        
        # 检查登录是否成功（大多数API使用0表示成功，但有些可能使用1）
        if code in [0, 1] and data.get("data") and data["data"].get("accessToken"):
            token = data["data"]["accessToken"]
            # 同时设置Authorization和Access-Token头部
            session.headers.update({"Authorization": f"Bearer {token}"})
            session.headers.update({"Access-Token": token})
            print("✅ GET登录成功提取 token，将在后续请求中使用。")
            print("✅ 同时设置Authorization和Access-Token头部")
            # 显示cookie信息
            if session.cookies:
                print(f"🍪 登录后获取到的Cookies: {dict(session.cookies)}")
            return token
        else:
            # 更详细的错误信息
            error_info = f"code: {code}"
            if msg:
                error_info += f", message: {msg}"
            print(f"❌ 登录失败：{error_info}")
            # 特别处理常见的认证错误
            if code == 100 or "Bad credentials" in str(msg):
                print("🔒 可能的原因：用户名或密码不正确，请检查login_api参数")
            return None
    except requests.RequestException as e:
        print(f"⚠️ 登录请求失败: {e}")
        print("📡 可能的原因：网络问题、接口地址错误或服务器不可用")
        return None
    except json.JSONDecodeError:
        print("⚠️ 登录接口返回的不是有效的JSON格式")
        return None
    except Exception as e:
        print(f"⚠️ 登录处理出错: {e}")
        return None


# ---------------- 拉取设备列表（分页） ----------------
def fetch_devices(session: requests.Session, devices_api: str, page_size: int = 100) -> List[Dict]:
    devices = []
    page = 1
    # 对于这个特定API，使用count参数而非page_size，并设置为15
    count = 15
    
    # 调试session信息
    print("🔍 会话信息调试:")
    print(f"   - Cookie数量: {len(session.cookies) if session.cookies else 0}")
    if session.cookies:
        print(f"   - Cookie详情: {dict(session.cookies)}")
    print(f"   - 当前Headers: {dict(session.headers)}")
    
    # 获取原始token（不带Bearer前缀）
    raw_token = session.headers.get("Authorization", "").replace("Bearer ", "")
    
    # 尝试使用登录响应中的原始响应头信息，确保会话一致性
    print("\n🔄 特殊处理：尝试直接使用session，不修改现有headers（保留登录时的原始状态）")
    try:
        print(f"🔍 请求设备列表: {devices_api}?page=1&count={count}")
        r = session.get(devices_api, params={"page": 1, "count": count}, timeout=15)
        print(f"📊 响应状态码: {r.status_code}")
        
        # 打印响应内容
        print(f"📋 响应内容 (前9999字符):")
        try:
            response_data = r.json()
            print(json.dumps(response_data, ensure_ascii=False, indent=2)[:9999])
        except:
            print(r.text[:9999])
        
        # 打印响应头部信息
        print("📡 响应头信息:")
        for key, value in r.headers.items():
            print(f"   - {key}: {value}")
        
        # 如果成功获取数据，继续使用这种认证方式获取所有页面
        if r.status_code == 200:
            print(f"✅ 认证成功!")
            
            # 处理当前页的数据
            j = r.json()
            device_list = None
            if isinstance(j, dict):
                print(f"📊 设备接口响应结构: {list(j.keys())}")
                
                # 优先处理当前平台特定的结构 data.list
                if "data" in j and isinstance(j["data"], dict) and "list" in j["data"]:
                    print("✅ 检测到 data.list 结构，使用此路径")
                    device_list = j["data"]["list"]
                    # 检查是否还有下一页
                    has_next_page = j["data"].get("hasNextPage", False)
                    print(f"📄 第1页包含{len(device_list)}台设备，hasNextPage={has_next_page}")
                    devices.extend(device_list)
                    
                    # 继续获取剩余页面
                    page = 2
                    while has_next_page and page <= 500:
                        print(f"🔍 请求第 {page} 页设备列表")
                        r_page = session.get(devices_api, params={"page": page, "count": count}, timeout=15)
                        if r_page.status_code == 200:
                            j_page = r_page.json()
                            if "data" in j_page and isinstance(j_page["data"], dict) and "list" in j_page["data"]:
                                page_device_list = j_page["data"]["list"]
                                devices.extend(page_device_list)
                                has_next_page = j_page["data"].get("hasNextPage", False)
                                print(f"📄 第{page}页包含{len(page_device_list)}台设备，累计{len(devices)}台，hasNextPage={has_next_page}")
                            else:
                                print(f"⚠️ 第{page}页响应结构异常，停止分页获取")
                                break
                        else:
                            print(f"⚠️ 第{page}页请求失败，状态码: {r_page.status_code}")
                            break
                        page += 1
                else:
                    print("⚠️ 响应结构不符合预期，无法获取设备列表")
            
            print(f"✅ 总共获取到 {len(devices)} 台设备")
            return devices
    except Exception as e:
        print(f"❌ 直接使用session认证失败: {e}")
    
    # 扩展的认证方式尝试列表，包括更多可能的头部组合
    auth_methods = [
        {"name": "Access-Token头部（从登录响应头提取）", "headers": {"Access-Token": raw_token}},
        {"name": "Bearer Token (原方式)", "headers": {"Authorization": f"Bearer {raw_token}"}},
        {"name": "X-Token", "headers": {"X-Token": raw_token}},
        {"name": "token头部", "headers": {"token": raw_token}},
        {"name": "Authorization无Bearer", "headers": {"Authorization": raw_token}},
        {"name": "X-Auth-Token", "headers": {"X-Auth-Token": raw_token}},
        {"name": "结合Cookie方式1", "headers": {"Authorization": f"Bearer {raw_token}", "X-Token": raw_token}},
        {"name": "结合Cookie方式2", "headers": {"Authorization": f"Bearer {raw_token}", "token": raw_token}},
        {"name": "Access-Token+Authorization组合", "headers": {"Access-Token": raw_token, "Authorization": f"Bearer {raw_token}"}}
    ]
    
    # 尝试不同的认证方式
    for auth_method in auth_methods:
        print(f"\n🔄 尝试认证方式: {auth_method['name']}")
        # 创建新的会话副本，避免修改原始会话
        temp_session = requests.Session()
        temp_session.cookies.update(session.cookies)
        temp_session.headers.update(session.headers)
        temp_session.headers.update(auth_method['headers'])
        
        print(f"📊 使用的Headers: {dict((k, v[:50] + '...' if k.lower() in ['authorization', 'x-token', 'token'] and len(v) > 50 else v) for k, v in temp_session.headers.items())}")
        
        try:
            print(f"🔍 请求设备列表: {devices_api}?page=1&count={count}")
            r = temp_session.get(devices_api, params={"page": 1, "count": count}, timeout=15)
            print(f"📊 响应状态码: {r.status_code}")
            
            # 打印响应内容
            print(f"📋 响应内容 (前9999字符):")
            try:
                response_data = r.json()
                print(json.dumps(response_data, ensure_ascii=False, indent=2)[:9999])
            except:
                print(r.text[:9999])
            
            # 打印响应头部信息
            print("📡 响应头信息:")
            for key, value in r.headers.items():
                print(f"   - {key}: {value}")
            
            # 如果成功获取数据，继续使用这种认证方式获取所有页面
            if r.status_code == 200:
                print(f"✅ {auth_method['name']} 认证成功!")
                # 更新原始session的headers为有效的认证方式
                session.headers.update(auth_method['headers'])
                
                # 处理当前页的数据
                j = r.json()
                device_list = None
                if isinstance(j, dict):
                    print(f"📊 设备接口响应结构: {list(j.keys())}")
                    
                    # 优先处理当前平台特定的结构 data.list
                    if "data" in j and isinstance(j["data"], dict) and "list" in j["data"]:
                        print("✅ 检测到 data.list 结构，使用此路径")
                        device_list = j["data"]["list"]
                        # 检查是否还有下一页
                        has_next_page = j["data"].get("hasNextPage", False)
                        print(f"📄 第1页包含{len(device_list)}台设备，hasNextPage={has_next_page}")
                        devices.extend(device_list)
                        
                        # 继续获取剩余页面
                        page = 2
                        while has_next_page and page <= 500:
                            print(f"🔍 请求第 {page} 页设备列表")
                            r_page = session.get(devices_api, params={"page": page, "count": count}, timeout=15)
                            if r_page.status_code == 200:
                                j_page = r_page.json()
                                if "data" in j_page and isinstance(j_page["data"], dict) and "list" in j_page["data"]:
                                    page_device_list = j_page["data"]["list"]
                                    devices.extend(page_device_list)
                                    has_next_page = j_page["data"].get("hasNextPage", False)
                                    print(f"📄 第{page}页包含{len(page_device_list)}台设备，累计{len(devices)}台，hasNextPage={has_next_page}")
                                else:
                                    print(f"⚠️ 第{page}页响应结构异常，停止分页获取")
                                    break
                            else:
                                print(f"⚠️ 第{page}页请求失败，状态码: {r_page.status_code}")
                                break
                            page += 1
                    else:
                        print("⚠️ 响应结构不符合预期，无法获取设备列表")
                
                print(f"✅ 总共获取到 {len(devices)} 台设备")
                return devices
            
        except Exception as e:
            print(f"❌ {auth_method['name']} 认证失败: {e}")
    
    # 如果所有认证方式都失败，尝试重新登录后再次请求
    print("\n🔄 所有认证方式失败，尝试清理会话并重新登录...")
    try:
        # 清理并重新登录可能会有帮助
        print("   - 清理会话cookies和headers...")
        session.cookies.clear()
        
        # 提示可能的问题
        print("\n❌ 认证持续失败，可能的原因：")
        print("   1. 登录返回的token不是用于设备列表API的正确token")
        print("   2. API可能需要特殊的认证流程，如先调用特定端点激活会话")
        print("   3. 可能存在跨域或IP限制问题")
        print("   4. 登录接口和设备接口可能不是同一个认证系统")
        print("   5. 可能需要特殊的登录后初始化步骤")
    except Exception as e:
        print(f"❌ 处理认证失败: {e}")
    
    return devices

# ---------------- 获取设备通道ID ----------------
def get_device_channels(session: requests.Session, host_no_port: str, deviceId: str, 
                       page=1, count=15, query="", online="", channelType="") -> List[Dict]:
    """
    通过API接口获取设备的通道列表
    
    Args:
        session: 请求会话
        host_no_port: 主机地址（不含端口）
        deviceId: 设备ID
        page: 页码（默认1）
        count: 每页数量（默认15）
        query: 搜索关键词（默认空）
        online: 在线状态过滤（默认空，不过滤）
        channelType: 通道类型过滤（默认空，不过滤）
    """
    channels = []
    try:
        # 动态构建查询参数
        params = f"page={page}&count={count}&query={query}&online={online}&channelType={channelType}"
        channels_api = f"http://{host_no_port}:88/api/device/query/devices/{deviceId}/channels?{params}"
        print(f"📋 获取设备 {deviceId} 的通道列表: {channels_api}")
        
        # 其余代码保持不变...
        
        # 确保session有正确的headers
        if 'Accept' not in session.headers:
            session.headers.update({"Accept": "application/json"})
        
        # 发送请求获取通道列表
        response = session.get(channels_api, timeout=10)
        response.raise_for_status()
        
        # 解析响应
        data = response.json()
        print(f"📊 通道接口响应: {data}")
        
        # 检查响应结构
        if isinstance(data, dict) and "data" in data:
            # 处理可能的不同结构
            if isinstance(data["data"], list):
                # 直接返回data列表
                channels = data["data"]
            elif isinstance(data["data"], dict) and "list" in data["data"]:
                # 返回data.list列表
                channels = data["data"]["list"]
            else:
                print(f"⚠️ 通道列表响应结构未知: {data}")
        
        print(f"✅ 设备 {deviceId} 获取到 {len(channels)} 个通道")
    except Exception as e:
        print(f"❌ 获取设备 {deviceId} 的通道列表失败: {str(e)}")
    return channels

# ---------------- 生成流地址 ----------------
def build_stream_urls_from_devices(devices: List[Dict], host_no_port: str, session: requests.Session = None) -> List[str]:
    urls = []
    for d in devices:
        deviceId = None
        for k in ("deviceId","id","device_id","stream_code"):
            if k in d and d[k] is not None:
                deviceId = str(d[k])
                break
        if not deviceId:
            continue
        
        # 默认为None，将通过API获取
        second_id = None
        
        # 如果提供了session，尝试通过API获取通道ID
        if session:
            channels = get_device_channels(session, host_no_port, deviceId)
            if channels:
                # 获取第一个通道的ID作为second_id
                # 实际使用时可能需要根据通道类型或其他条件选择合适的通道
                first_channel = channels[0]
                # 尝试多种可能的通道ID字段
                for ch_key in ("channelId", "id", "channel_code"):
                    if ch_key in first_channel and first_channel[ch_key] is not None:
                        second_id = str(first_channel[ch_key])
                        break
                print(f"✅ 设备 {deviceId} 获取到通道ID: {second_id}")
        
        # 如果没有通过API获取到通道ID，使用备用方法（原有的加1逻辑）
        if not second_id:
            print(f"⚠️ 无法通过API获取设备 {deviceId} 的通道ID，使用备用方法")
            try:
                # 将设备ID视为整数并加1
                device_id_int = int(deviceId)
                second_id = str(device_id_int + 1)
            except ValueError:
                # 如果转换失败，保持原样
                second_id = deviceId
        
        # 生成流地址
        url = f"ws://{host_no_port}:1480/rtp/{deviceId}_{second_id}.live.flv"
        print(f"📹 生成设备流地址: {url}")
        urls.append(url)
    return urls

# ---------------- ffmpeg 抓样 ----------------
def capture_stream(ffmpeg_exe: str, url: str, seconds: int, out_dir: str) -> dict:
    # 确保采样时间有效
    seconds = max(10, seconds)  # 至少采样10秒，防止过短
    """
    捕获视频流并返回结果信息，包括：
    - status: "online", "offline", "error"
    - file: 视频文件路径（如果成功）
    - error: 错误信息（如果失败）
    """
    result = {
        "status": "error",
        "file": None,
        "error": None
    }
    
    # 检查ffmpeg路径是否存在
    if not os.path.exists(ffmpeg_exe):
        result["error"] = f"ffmpeg可执行文件不存在: {ffmpeg_exe}"
        return result
    
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, f"sample_{int(time.time())}.mp4")
    input_url = ws_to_http(url)
    
    print(f"📹 开始捕获流: {url}")
    print(f"   → 转换为HTTP地址: {input_url}")
    print(f"   → 输出文件: {out_file}")
    
    # 尝试多种FFmpeg命令方案，增加更简单和更基础的选项
    # 修改命令，添加进度输出参数 -progress pipe:1
    ffmpeg_commands = [
        # 方案1: 使用libx264编码，更兼容，明确指定采样时间
        f'"{ffmpeg_exe}" -y -v error -fflags +discardcorrupt -rw_timeout 15000000 -i "{input_url}" -t {seconds} -an -c:v libx264 -preset ultrafast -crf 30 -threads 1 -progress pipe:1 "{out_file}"',
        # 方案2: 使用更简单的参数
        f'"{ffmpeg_exe}" -y -v error -fflags +discardcorrupt -rw_timeout 15000000 -i "{input_url}" -t {seconds} -an -c:v copy -progress pipe:1 "{out_file}"',
        # 方案3: 使用mjpeg编码（更简单的格式）
        f'"{ffmpeg_exe}" -y -v error -fflags +discardcorrupt -rw_timeout 15000000 -i "{input_url}" -t {seconds} -an -c:v mjpeg -q:v 3 -threads 1 -progress pipe:1 "{out_file}"',
        # 方案4: 极简参数，只做基本的流捕获
        f'"{ffmpeg_exe}" -y -v error -timeout 30 -i "{input_url}" -t {seconds} -c copy -progress pipe:1 "{out_file}"',
        # 方案5: 尝试不同的容器格式
        f'"{ffmpeg_exe}" -y -v error -fflags +discardcorrupt -rw_timeout 15000000 -i "{input_url}" -t {seconds} -an -c:v libx264 -preset ultrafast -f mp4 -progress pipe:1 "{out_file}"'
    ]
    
    # 尝试每种FFmpeg命令方案
    for i, cmd in enumerate(ffmpeg_commands):
        print(f"   📋 尝试FFmpeg方案 {i+1}: {cmd}")
        
        try:
            # 使用更合理的超时设置
            timeout = seconds + 30
            print(f"   ⏳ 执行中，超时设置: {timeout}秒...")
            
            # 创建进度条
            with tqdm(total=seconds, desc=f"   📊 处理进度", unit="s", dynamic_ncols=True, mininterval=0.1, smoothing=0.1) as pbar:
                # 使用Popen而不是run，以便实时读取输出
                proc = subprocess.Popen(
                    shlex.split(cmd),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    universal_newlines=True
                )
                
                # 实时读取输出并更新进度条
                total_frames = 0
                duration = seconds  # 使用传入的采样时间
                start_time = time.time()
                last_update_time = 0
                
                while proc.poll() is None:
                    # 读取stdout（包含进度信息）
                    if proc.stdout:
                        # 非阻塞读取，避免在没有输出时阻塞
                        line = proc.stdout.readline()
                        if line:
                            # 尝试解析进度信息（多种格式）
                            if line.startswith('out_time_ms='):
                                try:
                                    # 获取毫秒数并转换为秒
                                    ms = int(line.split('=')[1])
                                    current_time = ms / 1000000.0
                                    # 更新进度条
                                    pbar.n = min(current_time, duration)
                                    pbar.refresh()
                                    last_update_time = time.time()
                                except:
                                    pass
                            elif line.startswith('out_time='):
                                try:
                                    # 处理 HH:MM:SS.xxx 格式的时间
                                    time_str = line.split('=')[1].strip()
                                    h, m, s = time_str.split(':')
                                    current_time = int(h) * 3600 + int(m) * 60 + float(s)
                                    pbar.n = min(current_time, duration)
                                    pbar.refresh()
                                    last_update_time = time.time()
                                except:
                                    pass
                            elif line.startswith('total_frames='):
                                try:
                                    total_frames = int(line.split('=')[1])
                                except:
                                    pass
                    
                    # 备选进度更新机制：如果超过2秒没有从FFmpeg获取到进度信息
                    # 则基于经过时间更新进度条
                    current_time_now = time.time()
                    if current_time_now - last_update_time > 2.0:
                        elapsed = current_time_now - start_time
                        estimated_progress = min(elapsed, duration)
                        pbar.n = estimated_progress
                        pbar.refresh()
                    
                    # 检查是否超时
                    if proc.poll() is None:
                        # 短暂睡眠避免CPU占用过高
                        time.sleep(0.1)
                
                # 确保进度条完成到100%
                pbar.n = duration
                pbar.refresh()
                
                # 等待进程完成并获取返回码
                proc.wait(timeout=1)  # 给予1秒的宽限期
                
                # 获取输出
                stdout, stderr = proc.communicate()
            
            # 分析输出
            stdout = stdout or ""
            stderr = stderr or ""
            
            print(f"   📊 执行结果: 返回码={proc.returncode}")
            print(f"   📋 标准错误输出 (前500字符): {stderr[:500]}...")
            print(f"   📋 总帧数: {total_frames}")
            
            # 检查是否成功
            if proc.returncode == 0 and os.path.exists(out_file) and os.path.getsize(out_file) > 1024:
                file_size = os.path.getsize(out_file)
                print(f"   ✅ 捕获成功! 文件大小: {file_size/1024:.2f} KB")
                result["status"] = "online"
                result["file"] = out_file
                return result
            else:
                # 获取错误输出（不转为小写，因为404错误需要精确匹配）
                error_output = stderr
                
                # 立即检测离线状态，如果确认离线则直接返回
                
                # 1. 检查404错误，这是一个非常明确的离线状态
                if FOUR_OH_FOUR_OFFLINE and "404 Not Found" in error_output:
                    print(f"   ❌ 检测到404错误，设备明确离线，立即跳过")
                    result["status"] = "offline"
                    result["error"] = f"设备离线(404): URL不存在"
                    return result
                
                # 2. 检查其他明确的离线关键词（使用小写进行匹配）
                error_output_lower = error_output.lower()
                if any(keyword in error_output_lower for keyword in OFFLINE_KEYWORDS):
                    print(f"   ❌ 检测到明确离线关键词，立即跳过")
                    result["status"] = "offline"
                    result["error"] = f"设备离线: {error_output[:100]}..."
                    return result
                
                # 网络问题关键词
                network_keywords = ["network", "connection", "timed out", "timeout"]
                
                # 格式相关关键词
                format_keywords = ["invalid data", "unexpected end", "corrupt", "invalid argument", "could not find codec"]
                
                # 其他错误情况处理
                if os.path.exists(out_file) and os.path.getsize(out_file) <= 1024:
                    print(f"   ⚠️ 文件过小，但仍可能包含有效信息")
                    # 不再直接标记为离线，而是继续尝试其他方案
                    result["error"] = "视频文件过小，但继续尝试其他方案"
                elif any(keyword in error_output_lower for keyword in network_keywords):
                    print(f"   ⚠️ 检测到网络相关错误")
                    # 网络问题继续尝试下一个方案
                    continue
                elif any(keyword in error_output_lower for keyword in format_keywords):
                    print(f"   ⚠️ 检测到格式相关错误，尝试下一个方案")
                    # 格式问题继续尝试下一个方案
                    continue
                else:
                    result["error"] = f"ffmpeg执行失败，返回码: {proc.returncode}"
                    print(f"   ❌ 执行失败，尝试下一个方案")
                    
        except subprocess.TimeoutExpired:
            print(f"   ⚠️ 执行超时")
            # 超时不一定表示设备离线，可能是网络延迟，继续尝试其他方案
            result["error"] = "执行超时，继续尝试其他方案"
        except FileNotFoundError:
            print(f"   ❌ 找不到FFmpeg可执行文件")
            result["error"] = f"找不到FFmpeg可执行文件: {ffmpeg_exe}"
            return result
        except PermissionError:
            print(f"   ❌ 无权限执行FFmpeg")
            result["error"] = f"无权限执行FFmpeg: {ffmpeg_exe}"
            return result
        except Exception as e:
            print(f"   ❌ 执行出错: {str(e)}")
            result["error"] = f"ffmpeg错误: {str(e)}"
    
    # 所有方案都失败后，尝试生成一个模拟的测试文件
    try:
        print("   📋 所有FFmpeg方案都失败，尝试生成测试文件...")
        # 生成一个简单的空白帧测试文件
        import cv2
        import numpy as np
        
        # 创建一个空白图像
        height, width = 480, 640
        blank_frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # 保存为JPG作为测试
        test_file = os.path.join(out_dir, f"test_{int(time.time())}.jpg")
        cv2.imwrite(test_file, blank_frame)
        
        if os.path.exists(test_file):
            print(f"   ✅ 成功生成测试文件: {test_file}")
            # 先检查是否有明确的离线迹象
            if "connection refused" in result.get("error", "").lower() or "404" in result.get("error", ""):
                result["status"] = "offline"
                result["file"] = test_file
                result["error"] = "明确离线：" + result.get("error", "")
    except Exception as e:
        print(f"   ❌ 生成测试文件失败: {str(e)}")
    
    # 最终状态处理：如果仍然是error，尝试使用curl或wget测试URL是否可达
    if result["status"] == "error":
        print(f"   🔍 尝试验证URL可达性: {input_url}")
        try:
            # 使用Python内置库测试URL
            import socket
            from urllib.parse import urlparse
            
            parsed = urlparse(input_url)
            if parsed.scheme == 'http' or parsed.scheme == 'https':
                # 简单的socket连接测试
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(5)
                port = parsed.port or (443 if parsed.scheme == 'https' else 80)
                result_code = sock.connect_ex((parsed.hostname, port))
                sock.close()
                
                if result_code == 0:
                    print(f"   ✅ URL主机可连接，但可能存在流格式或权限问题")
                    # 主机可连接但流获取失败，仍视为有问题，保持error状态
                    # 只有在特殊情况下才使用unknown状态
                    result["error"] = f"URL主机可连接，但无法获取视频流：{result['error']}"
                else:
                    print(f"   ⚠️ 无法连接到URL主机")
                    # 主机不可连接，明确标记为离线
                    result["status"] = "offline"
                    result["error"] = "无法连接到URL主机，设备可能离线"
        except Exception as e:
            print(f"   ❌ URL验证失败: {str(e)}")
    
    return result

# ---------------- 视频分析（OpenCV） ----------------
def time_str_to_seconds(time_str):
    """将时间字符串转换为秒数"""
    try:
        # 支持冒号或中文冒号
        time_str = time_str.replace('：', ':')
        h, m, s = map(int, time_str.split(':'))
        return h * 3600 + m * 60 + s
    except Exception:
        return None

def extract_time_from_text(texts):
    """从OCR识别结果中提取时间字符串"""
    import re
    for t in texts:
        # 匹配 HH:MM:SS 格式
        match = re.search(r'(\d{2}[:：]\d{2}[:：]\d{2})', t)
        if match:
            return match.group(1)
    return None

def analyze_video_file(video_path: str, snapshot_dir: str, sample_rate: int = SAMPLE_RATE) -> Dict:
    if not video_path or not os.path.exists(video_path):
        return {"error":"no_file","duration":0,"frame_count":0,"sampled_frames":0,"freeze_count":0,"max_freeze_dur":0,"blur_count":0,"black_count":0,"snapshots":[], "events": {"freeze": [], "blur": [], "black": []}}

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"error":"open_failed","duration":0,"frame_count":0,"sampled_frames":0,"freeze_count":0,"max_freeze_dur":0,"blur_count":0,"black_count":0,"snapshots":[]}

    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = frame_count / fps if fps>0 else 0.0
    step = max(1, int(round(fps / sample_rate)))

    # 创建本地OCR状态变量
    local_use_ocr = USE_OCR_TIME_DETECTION and OCR_AVAILABLE
    
    # 初始化OCR（如果可用）
    ocr_reader = None
    
    if local_use_ocr:
        try:
            # 导入放在函数内部，避免依赖问题
            import easyocr
            import logging
            
            # 暂时抑制easyocr的日志输出
            previous_level = logging.getLogger('easyocr').level
            logging.getLogger('easyocr').setLevel(logging.ERROR)
            
            # 尝试自动使用GPU（如果可用），否则使用CPU
            try:
                # 首先尝试GPU模式
                ocr_reader = easyocr.Reader(['ch_sim', 'en'], gpu=True)
                print(f"✅ OCR初始化成功 (GPU模式)")
            except:
                # GPU不可用，回退到CPU模式
                ocr_reader = easyocr.Reader(['ch_sim', 'en'], gpu=False)
                print(f"✅ OCR初始化成功 (CPU模式)")
            
            # 恢复日志级别
            logging.getLogger('easyocr').setLevel(previous_level)
            
        except Exception as e:
            print(f"❌ OCR初始化失败: {e}")
            local_use_ocr = False

    # 常规检测变量
    prev_gray = None
    freeze_start = None
    freezes = []
    blur_events = []
    black_events = []
    snapshots = []
    idx = 0
    sampled = 0
    
    # 双通道检测变量
    # OCR时间检测变量
    prev_time_str = None
    freeze_frames_count = 0  # 用于OCR时间检测
    jump_time_events = []
    time_based_freezes = []
    # 帧差检测变量
    frame_diff_count = 0     # 用于帧差检测的计数
    frame_based_freezes = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        idx += 1
        if idx % step != 0:
            continue
        sampled += 1
        ts = idx / fps if fps>0 else sampled
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 黑屏检测
        mean_g = float(np.mean(gray))
        if mean_g < BLACK_MEAN_THRESH:
            black_events.append({"ts":round(ts,3),"mean":round(mean_g,2)})
            if len(snapshots) < 4:
                p=os.path.join(snapshot_dir,f"black_{idx}.jpg"); cv2.imwrite(p, frame); snapshots.append(p.replace('\\', '/'))

        # 模糊检测
        var_lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if var_lap < BLUR_LAPLACIAN_THRESH:
            blur_events.append({"ts":round(ts,3),"var":round(var_lap,2)})
            if len(snapshots) < 6:
                p=os.path.join(snapshot_dir,f"blur_{idx}.jpg"); cv2.imwrite(p, frame); snapshots.append(p.replace('\\', '/'))

        # 双通道卡顿检测
        # 通道A：OCR时间检测（独立运行）
        if local_use_ocr:
            try:
                # 提取时间区域并预处理
                x1, y1, x2, y2 = TIME_REGION
                time_area = frame[y1:y2, x1:x2]
                time_gray = cv2.cvtColor(time_area, cv2.COLOR_BGR2GRAY)
                time_gray = cv2.medianBlur(time_gray, 3)
                _, time_binary = cv2.threshold(time_gray, 180, 255, cv2.THRESH_BINARY)
                
                # OCR识别
                result = ocr_reader.readtext(time_binary)
                texts = [text[1] for text in result]
                current_time_str = extract_time_from_text(texts)
                
                if current_time_str:
                    # 时间比较
                    if current_time_str == prev_time_str:
                        freeze_frames_count += 1
                        if freeze_frames_count == FREEZE_FRAMES_THRESH:
                            # 开始卡顿事件
                            freeze_start = ts - (FREEZE_FRAMES_THRESH - 1)
                    else:
                        # 时间变化，检查是否结束卡顿
                        if freeze_frames_count >= FREEZE_FRAMES_THRESH and freeze_start is not None:
                            dur = ts - freeze_start
                            # 只记录持续时间达到最小要求的冻结
                            if dur >= FREEZE_MIN_SEC:
                                time_based_freezes.append({
                                    "start": round(freeze_start, 3),
                                    "end": round(ts, 3),
                                    "dur": round(dur, 3),
                                    "type": "time_freeze"
                                })
                                if len(snapshots) < 6:
                                    p=os.path.join(snapshot_dir,f"freeze_{idx}.jpg"); cv2.imwrite(p, frame); snapshots.append(p.replace('\\', '/'))
                        
                        # 检查时间跳变
                        if prev_time_str and current_time_str:
                            prev_sec = time_str_to_seconds(prev_time_str)
                            curr_sec = time_str_to_seconds(current_time_str)
                            if prev_sec and curr_sec and abs(curr_sec - prev_sec) > JUMP_TIME_THRESH:
                                jump_time_events.append({
                                    "ts": round(ts, 3),
                                    "prev": prev_time_str,
                                    "curr": current_time_str,
                                    "diff": abs(curr_sec - prev_sec)
                                })
                        
                        freeze_frames_count = 0
                        freeze_start = None
                    prev_time_str = current_time_str
            except Exception as e:
                print(f"⚠️ OCR处理错误: {e}")
        
        # 通道B：帧差检测（独立运行，无论OCR是否启用）
        if prev_gray is not None:
            diff_mean = float(np.mean(cv2.absdiff(gray, prev_gray)))
            # 使用配置的阈值
            if diff_mean < FREEZE_DIFF_THRESH:
                # 只有当连续多帧都小于阈值时才开始记录冻结
                frame_diff_count += 1
                if frame_diff_count >= 10 and freeze_start is None:  # 需要连续10帧都低于阈值
                    freeze_start = ts
            else:
                # 重置计数
                frame_diff_count = 0
                if freeze_start is not None:
                    dur = ts - freeze_start
                    # 只记录持续时间达到最小要求的冻结
                    if dur >= FREEZE_MIN_SEC:
                        frame_based_freezes.append({
                            "start": round(freeze_start, 3),
                            "end": round(ts, 3),
                            "dur": round(dur, 3),
                            "type": "frame_diff"
                        })
                        if len(snapshots) < 6:
                            p=os.path.join(snapshot_dir,f"freeze_{idx}.jpg"); cv2.imwrite(p, frame); snapshots.append(p.replace('\\', '/'))
                    freeze_start = None
        
        prev_gray = gray
    
    # 处理结束时的OCR时间卡顿
    if local_use_ocr and freeze_start is not None:
        dur = duration - freeze_start
        if dur >= FREEZE_MIN_SEC:
            time_based_freezes.append({
                "start": round(freeze_start, 3),
                "end": round(duration, 3),
                "dur": round(dur, 3),
                "type": "time_freeze"
            })
    
    # 处理结束时的帧差卡顿
    if freeze_start is not None:
        dur = duration - freeze_start
        if dur >= FREEZE_MIN_SEC:
            frame_based_freezes.append({
                "start": round(freeze_start, 3),
                "end": round(duration, 3),
                "dur": round(dur, 3),
                "type": "frame_diff"
            })
    
    # 双通道综合判定：合并OCR和帧差结果
    # 优先使用OCR时间检测结果，同时添加帧差检测的结果（避免遗漏）
    if local_use_ocr:
        # 使用OCR时间冻结结果作为主要依据
        for freeze in time_based_freezes:
            freezes.append(freeze)
        # 添加帧差检测结果中未被OCR检测到的卡顿
        for freeze in frame_based_freezes:
            # 检查是否与OCR结果重叠（避免重复计数）
            overlap = False
            for ocr_freeze in time_based_freezes:
                # 如果时间范围有重叠，则认为是同一个卡顿事件
                if not (freeze["end"] < ocr_freeze["start"] or freeze["start"] > ocr_freeze["end"]):
                    overlap = True
                    break
            if not overlap:
                freezes.append(freeze)
    else:
        # 仅使用帧差检测结果
        freezes = frame_based_freezes
    
    # 添加跳帧事件到events中
    events = {
        "freeze": freezes,
        "blur": blur_events,
        "black": black_events,
        "time_based_freezes": time_based_freezes,
        "frame_based_freezes": frame_based_freezes
    }
    
    # 如果有OCR跳帧事件，也添加进去
    if jump_time_events:
        events["jump"] = jump_time_events
    
    summary = {
        "error": None,
        "duration": round(duration,2),
        "frame_count": frame_count,
        "sampled_frames": sampled,
        "freeze_count": len(freezes),
        "max_freeze_dur": max([f["dur"] for f in freezes]) if freezes else 0,
        "blur_count": len(blur_events),
        "black_count": len(black_events),
        "jump_count": len(jump_time_events) if jump_time_events else 0,
        "snapshots": snapshots,
        "events": events,
        "detection_mode": "OCR_TIME_BASED" if local_use_ocr else "FRAME_DIFF_BASED"
    }
    return summary

# ---------------- 报告 ----------------

def generate_reports(all_results: List[Dict], html_path=REPORT_HTML, json_path=REPORT_JSON, excel_path=REPORT_EXCEL):
    # 预处理设备状态：删除错误设备，将非离线设备规整为未知设备
    processed_results = []
    for result in all_results:
        # 跳过错误设备
        if result.get("status") == "error":
            continue
        
        # 更新状态：非离线且非在线的设备改为未知
        if result.get("status") not in ["online", "offline"]:
            result["status"] = "unknown"
            # 保留原有错误信息
            if "error_message" not in result and result.get("summary", {}).get("error"):
                result["error_message"] = f"状态未知: {result['summary']['error']}"
        
        processed_results.append(result)
    
    # 使用处理后的结果列表
    all_results = processed_results
    
    # 更新结果，添加状态信息并优化状态判断
    for result in all_results:
        # 优先使用已有的status
        if "status" not in result:
            # 基于摘要信息判断状态
            if result.get("summary", {}).get("error") == "no_file":
                result["status"] = "offline"
            elif result.get("summary", {}).get("error"):
                # 细化错误判断，更准确地识别离线情况
                error_msg = result.get("summary", {}).get("error", "").lower()
                if any(kw in error_msg for kw in ["offline", "no connection", "cannot connect", "refused", "timeout", "404"]):
                    result["status"] = "offline"
                else:
                    result["status"] = "unknown"  # 非离线错误统一为未知
            else:
                result["status"] = "online"
    
    # 计算统计信息
    total_devices = len(all_results)
    online_devices = sum(1 for r in all_results if r.get("status") == "online")
    unknown_devices = sum(1 for r in all_results if r.get("status") == "unknown")
    offline_devices = sum(1 for r in all_results if r.get("status") == "offline")
    error_devices = 0  # 错误设备已被删除
    
    total_freezes = sum(r.get("summary", {}).get("freeze_count", 0) for r in all_results)
    total_blurs = sum(r.get("summary", {}).get("blur_count", 0) for r in all_results)
    total_blacks = sum(r.get("summary", {}).get("black_count", 0) for r in all_results)
    total_jumps = sum(r.get("summary", {}).get("jump_count", 0) for r in all_results)
    
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(all_results, jf, ensure_ascii=False, indent=2)

    # excel
        try:
            # 检查openpyxl模块是否安装
            try:
                import openpyxl
            except ImportError:
                print("⚠ 未安装openpyxl模块，尝试使用xlsxwriter...")
                try:
                    import xlsxwriter
                    engine = 'xlsxwriter'
                except ImportError:
                    print("⚠ 也未安装xlsxwriter模块，尝试使用默认引擎...")
                    engine = None
            else:
                engine = 'openpyxl'
                
            rows=[]
            for r in all_results:
                s=r.get("summary",{})
                rows.append({
                    "地址": r.get("url"),
                    "状态": "在线" if r.get("status") == "online" else ("未知" if r.get("status") == "unknown" else ("离线" if r.get("status") == "offline" else "错误")),
                    "错误信息": r.get("error_message", ""),
                    "时长(s)": s.get("duration"),
                    "帧数": s.get("frame_count"),
                    "采样帧": s.get("sampled_frames"),
                    "冻结次数": s.get("freeze_count"),
                    "最长卡顿(s)": s.get("max_freeze_dur"),
                    "模糊次数": s.get("blur_count"),
                    "黑屏次数": s.get("black_count"),
                    # 移除评分列
                })
            df=pd.DataFrame(rows)
            
            # 使用适当的引擎或降级到CSV
            if engine:
                df.to_excel(excel_path, index=False, engine=engine)
                print(f"✅ Excel报告已生成: {excel_path}")
            else:
                # 降级到CSV格式
                csv_path = excel_path.replace('.xlsx', '.csv')
                df.to_csv(csv_path, index=False, encoding='utf-8-sig')
                print(f"⚠ Excel生成失败，已生成CSV替代: {csv_path}")
                
        except Exception as e:
            # 生成CSV作为备选
            csv_path = excel_path.replace('.xlsx', '.csv')
            try:
                df=pd.DataFrame(rows)
                df.to_csv(csv_path, index=False, encoding='utf-8-sig')
                print(f"⚠ Excel生成失败: {str(e)}，已生成CSV替代: {csv_path}")
            except:
                print(f"⚠ 写 Excel 和 CSV 都失败：{str(e)}")

    # html
    tpl = """
    <!doctype html>
    <html><head><meta charset="utf-8"><title>视频质量检测报告</title>
    <style>
    body{font-family: "Microsoft YaHei"; margin:20px}
    table{border-collapse:collapse;width:100%}
    th,td{border:1px solid #ddd;padding:8px;text-align:left;vertical-align:top}
    th{background:#f4f4f4}
    img{height:80px;margin:4px;border-radius:4px}
    .ok{color:green}
    .bad{color:#e07}
    .warning{color:#f90}
    .status-online{background-color:#e6f7e6}
.status-offline{background-color:#ffebe6}
.status-unknown{background-color:#f5f5ff}
    .summary-box{background-color:#f9f9f9;padding:15px;border-radius:5px;margin-bottom:20px}
    .summary-grid{display:grid;grid-template-columns:repeat(auto-fit, minmax(200px, 1fr));gap:10px}
    .summary-item{background-color:white;padding:10px;border-radius:5px;text-align:center}
    .summary-number{font-size:24px;font-weight:bold}
    .summary-label{font-size:12px;color:#666}
    .event-list{font-size:12px;color:#666}
    </style></head><body>
    <h2>批量视频质量检测报告</h2>
    <p>生成时间：{{ now }}</p>
    
    <!-- 统计摘要 -->
    <div class="summary-box">
        <h3>检测统计</h3>
        <div class="summary-grid">
            <div class="summary-item">
                <div class="summary-number">{{ total_devices }}</div>
                <div class="summary-label">总设备数</div>
            </div>
            <div class="summary-item">
                <div class="summary-number" style="color:green">{{ online_devices }}</div>
                <div class="summary-label">在线设备</div>
            </div>
            <div class="summary-item">
                <div class="summary-number" style="color:red">{{ offline_devices }}</div>
                <div class="summary-label">离线设备</div>
            </div>
            <div class="summary-item">
                <div class="summary-number" style="color:purple">{{ unknown_devices }}</div>
                <div class="summary-label">未知设备</div>
            </div>
            <div class="summary-item">
                <div class="summary-number">{{ total_freezes }}</div>
                <div class="summary-label">总冻结次数</div>
            </div>
            <div class="summary-item">
                <div class="summary-number">{{ total_blurs }}</div>
                <div class="summary-label">总模糊次数</div>
            </div>
            <div class="summary-item">
                <div class="summary-number">{{ total_blacks }}</div>
                <div class="summary-label">总黑屏次数</div>
            </div>
            <div class="summary-item">
                <div class="summary-number">{{ total_jumps|default(0) }}</div>
                <div class="summary-label">总跳帧次数</div>
            </div>
            <!-- 移除平均评分统计 -->
        </div>
    </div>
    
    <table>
    <thead><tr><th>#</th><th>流地址</th><th>状态</th><th>结果摘要</th><th>异常事件</th><th>问题截图</th></tr></thead>
    <tbody>
    {% for item in results %}
      <tr class="status-{{ item.status }}">
        <td>{{ loop.index }}</td>
        <td style="word-break:break-all">{{ item.url }}</td>
        <td>
          {% if item.status == 'online' %}
            <span class="ok">在线</span>
          {% elif item.status == 'offline' %}
            <span class="bad">离线</span><br>{{ item.error_message }}
          {% elif item.status == 'unknown' %}
            <span class="warning">未知</span><br>{{ item.error_message }}
          {% endif %}
        </td>
        <td>
          {% if item.status == 'online' %}
            时长: {{ item.summary.duration }} s<br/>
            冻结: {{ item.summary.freeze_count }} 次<br/>
            最长卡顿: {{ item.summary.max_freeze_dur }} s<br/>
            模糊: {{ item.summary.blur_count }} 次<br/>
            黑屏: {{ item.summary.black_count }} 次
          {% endif %}
        </td>
        <!-- 移除评分列 -->
        <td>
          {% if item.status == 'online' %}
            <!-- 显示详细事件 -->
            {% if item.summary.events.freeze %}
              <div class="event-list">
                <strong>卡顿事件:</strong><br>
                {% for event in item.summary.events.freeze[:5] %}  <!-- 只显示前5个 -->
                  {{ event.start }}s - {{ event.end }}s ({{ event.dur }}s)<br>
                {% endfor %}
                {% if item.summary.events.freeze|length > 5 %}
                  ...等{{ item.summary.events.freeze|length - 5 }}个事件
                {% endif %}
              </div>
            {% endif %}
            
            {% if item.summary.events.blur %}
              <div class="event-list">
                <strong>模糊事件:</strong><br>
                {% for event in item.summary.events.blur[:5] %}
                  {{ event.ts }}s (值:{{ event.var }})<br>
                {% endfor %}
                {% if item.summary.events.blur|length > 5 %}
                  ...等{{ item.summary.events.blur|length - 5 }}个事件
                {% endif %}
              </div>
            {% endif %}
            
            {% if item.summary.events.black %}
              <div class="event-list">
                <strong>黑屏事件:</strong><br>
                {% for event in item.summary.events.black[:5] %}
                  {{ event.ts }}s (值:{{ event.mean }})<br>
                {% endfor %}
                {% if item.summary.events.black|length > 5 %}
                  ...等{{ item.summary.events.black|length - 5 }}个事件
                {% endif %}
              </div>
            {% endif %}
          {% endif %}
        </td>
        <td>
          {% if item.summary.snapshots %}
            {% for s in item.summary.snapshots %}
              <div style="margin-bottom:5px">
                <img src="{{ s.replace('\\\\', '/') }}" title="{{ s }}" />
                <div style="font-size:10px;color:#999">{{ s.split('\\\\')[-1] }}</div>
              </div>
            {% endfor %}
          {% else %}无异常截图{% endif %}
        </td>
      </tr>
    {% endfor %}
    </tbody></table>
    </body></html>
    """
    template=Template(tpl)
    with open(html_path,"w",encoding="utf-8") as hf:
        hf.write(template.render(
            results=all_results, 
            now=time.strftime("%Y-%m-%d %H:%M:%S"),
            total_devices=total_devices,
            online_devices=online_devices,
            unknown_devices=unknown_devices,  # 新增未知状态统计
            offline_devices=offline_devices,
            error_devices=error_devices,
            total_freezes=total_freezes,
            total_blurs=total_blurs,
            total_blacks=total_blacks,
            total_jumps=total_jumps,
            # 移除平均评分参数
        ))
    print("报告已生成：", html_path, json_path, excel_path)
    print(f"\n📊 检测统计：")
    print(f"   总设备数: {total_devices}")
    print(f"   处理设备数: {len(all_results)}")
    if 'skipped_offline' in locals() and skipped_offline > 0:
        print(f"   跳过离线设备: {skipped_offline}")
    print(f"   在线设备: {online_devices} (正常)")
    print(f"   未知状态: {unknown_devices} (需要注意)")  # 新增未知状态统计
    print(f"   离线设备: {offline_devices} (异常)")
    print(f"   总冻结次数: {total_freezes}")
    print(f"   总模糊次数: {total_blurs}")
    print(f"   总黑屏次数: {total_blacks}")
    # 移除平均评分显示

# ---------------- 主流程 ----------------
def main():
    parser = argparse.ArgumentParser(description="自动化批量视频质量检测（自动从设备接口抓取）")
    parser.add_argument("--host", required=True, help="平台 host:port 示例 36.134.135.65:88")
    parser.add_argument("--login_api", required=True, help="登录 API（GET）示例 http://.../api/user/login?username=...&password=...")
    parser.add_argument("--devices_api", default="http://36.134.135.65:88/api/device/query/devices", help="设备列表 API")
    parser.add_argument("--sec", type=int, default=60, help="每路检测时长（秒）")
    parser.add_argument("--ffmpeg", default=FFMPEG_EXE, help="ffmpeg 可执行路径")
    parser.add_argument("--device", help="指定要检测的设备ID，如不指定则检测所有设备")
    parser.add_argument("--no_analysis", action="store_true", help="跳过视频质量分析，只获取设备状态信息")
    args = parser.parse_args()

    ffmpeg_exe = args.ffmpeg
    session = requests.Session()

    token = login_get_token(session, args.login_api)
    if token:
        print("✅ 提取到 accessToken (前9999位)：", token[:9999], "...")
    else:
        print("⚠️ 登录未返回 token（或解析失败），但我们将继续尝试用 session 请求设备接口（若接口需要 token 可能会 401）")

    # 拉取设备
    print("→ 拉取设备列表：", args.devices_api)
    # 确保session有Accept头，认证头已在login_get_token中设置（如果成功）
    session.headers.update({"Accept":"application/json"})
    devices = fetch_devices(session, args.devices_api, page_size=100)
    if not devices:
        print("❌ 未获取到设备，退出")
        sys.exit(1)
    
    # 如果指定了特定设备，过滤设备列表
    if args.device:
        filtered_devices = [d for d in devices if d.get('deviceId') == args.device or d.get('id') == args.device]
        if not filtered_devices:
            print(f"❌ 未找到设备ID为 '{args.device}' 的设备，退出")
            sys.exit(1)
        devices = filtered_devices
        print(f"✅ 找到设备ID为 '{args.device}' 的设备，将只检测这台设备")
    else:
        print(f"✅ 共获取到 {len(devices)} 台设备（示例第1项）：")
        print(json.dumps(devices[0], ensure_ascii=False, indent=2))

    host_no_port = args.host.split(":")[0]
    # 传入session以获取真实的通道ID
    urls = build_stream_urls_from_devices(devices, host_no_port, session)
    if not urls:
        print("❌ 未生成任何流地址，退出")
        sys.exit(1)

    # 写入 stream_list.txt
    with open(STREAM_LIST_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(urls))
    print("→ 已写入", STREAM_LIST_FILE, "共", len(urls), "条")
    
    # 开始处理视频流
    all_results = []
    skipped_offline = 0  # 统计跳过的离线设备数量
    print(f"\n🔍 开始检测 {len(urls)} 路视频流...\n")
    
    # 根据配置选择并行或串行处理
    if PARALLEL_PROCESSING:
        import concurrent.futures
        
        print(f"⚡ 启用并行处理，最大工作线程数: {MAX_WORKERS}")
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            # 提交所有任务
            future_to_url = {executor.submit(process_single_device, url, ffmpeg_exe, args.sec, WORK_DIR, args.no_analysis): url for url in urls}
            
            # 使用tqdm显示进度，添加参数确保自动刷新
            for future in tqdm(concurrent.futures.as_completed(future_to_url), total=len(urls), desc="检测进度", unit="路", dynamic_ncols=True, mininterval=0.1, smoothing=0.1):
                url = future_to_url[future]
                try:
                    result, is_skipped = future.result()
                    all_results.append(result)
                    if is_skipped:
                        skipped_offline += 1
                except Exception as e:
                    print(f"❌ 处理设备时发生异常: {url}, 异常: {str(e)}")
                    # 添加错误记录
                    all_results.append({
                        "url": url,
                        "status": "error",
                        "error_message": f"处理异常: {str(e)}",
                        "summary": {"error": "exception"},
                    })
    else:
        # 串行处理（兼容模式）
        print("🔄 使用串行处理模式")
        for url in tqdm(urls, desc="检测进度", unit="路", dynamic_ncols=True, mininterval=0.1, smoothing=0.1):
            result, is_skipped = process_single_device(url, ffmpeg_exe, args.sec, WORK_DIR, args.no_analysis)
            all_results.append(result)
            if is_skipped:
                skipped_offline += 1
                continue  # 跳过显示结果摘要
                
            # 显示当前结果摘要
            tqdm.write(f"📊 结果: {result['status']}")
            if result['status'] == "online":
                tqdm.write(f"   冻结: {result['summary']['freeze_count']}次 | 模糊: {result['summary']['blur_count']}次 | 黑屏: {result['summary']['black_count']}次")
    
    generate_reports(all_results)

# 单个设备处理函数，用于并行处理
def process_single_device(url, ffmpeg_exe, args_sec, work_dir, no_analysis=False):
    # 确保采样时间有效，默认为60秒
    sample_seconds = max(10, args_sec)  # 至少采样10秒
    import os
    from urllib.parse import urlparse
    import socket
    
    result = None
    device_info = {
        "url": url,
        "status": "error",
        "summary": {"error": "unknown_error"}
    }
    
    try:
        print(f"\n--- 采样并检测：{url}")
        
        # 快速检测URL是否明显不可用
        input_url = ws_to_http(url)
        if QUICK_OFFLINE_CHECK:
            try:
                parsed = urlparse(input_url)
                if parsed.scheme in ['http', 'https']:
                    # 先检查主机是否可连接
                    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    sock.settimeout(QUICK_CHECK_TIMEOUT)  # 使用配置的超时时间
                    port = parsed.port or (443 if parsed.scheme == 'https' else 80)
                    result_code = sock.connect_ex((parsed.hostname, port))
                    sock.close()
                    
                    # 如果主机完全不可连接，认为设备离线
                    if result_code != 0:
                        print(f"⏭️  设备明显离线，快速跳过(主机不可达): {url}")
                        device_info.update({
                            "status": "offline",
                            "summary": {"error": "host_unreachable"}
                        })
                        return device_info, True  # True表示跳过
            except Exception as e:
                # 检测失败不影响后续处理
                pass
        
        name = url.split("/")[-1].split(".")[0]
        out_dir = os.path.join(work_dir, name)
        snaps = os.path.join(out_dir, "snapshots")
        os.makedirs(snaps, exist_ok=True)
        
        # 捕获视频流，使用正确的采样时间
        capture_result = capture_stream(ffmpeg_exe, url, sample_seconds, out_dir)
        
        # 首先检查是否是明确的离线状态
        if capture_result["status"] == "offline" and SKIP_OFFLINE_DEVICES:
            print(f"⏭️  设备离线，直接跳过处理: {url}")
            device_info.update({
                "status": "offline",
                "summary": {"error": capture_result.get("error", "offline")}
            })
            return device_info, True  # True表示跳过
        
        # 根据捕获结果进行处理
        if capture_result["file"]:
            # 根据no_analysis参数决定是否执行视频分析
            status_text = "✅ 设备在线" if capture_result["status"] == "online" else "🔄 设备状态未知"
            
            if no_analysis:
                print(f"{status_text}，跳过视频分析，仅获取状态信息")
                # 创建简化的摘要信息
                file_size = os.path.getsize(capture_result["file"]) if os.path.exists(capture_result["file"]) else 0
                summary = {
                    "error": None,
                    "duration": sample_seconds,  # 实际采样时间
                    "frame_count": 0,
                    "sampled_frames": 0,
                    "file_size_kb": file_size / 1024 if file_size > 0 else 0,
                    "analysis_skipped": True
                }
            else:
                print(f"{status_text}，正在分析视频质量...")
                try:
                    summary = analyze_video_file(capture_result["file"], snaps, sample_rate=1)
                    # 只有online状态才计算分数
                    # 移除评分计算
                except Exception as e:
                    print(f"⚠️ 视频分析失败: {str(e)}")
                    summary = {
                        "error": "analysis_failed",
                        "duration": 0,
                        "frame_count": 0,
                        "sampled_frames": 0,
                        "freeze_count": 0,
                        "max_freeze_dur": 0,
                        "blur_count": 0,
                        "black_count": 0,
                        "snapshots": [],
                        "events": {"freeze": [], "blur": [], "black": []}
                    }
            
            device_info.update({
                "status": capture_result["status"],
                "summary": summary
                # 移除评分字段
            })
            # 显示更详细的状态信息
            if capture_result["status"] == "unknown" and capture_result.get("error"):
                print(f"📝 注意: {capture_result['error']}")
            return device_info, False
        elif capture_result["status"] == "offline":
            # 只有在非常确定的情况下才标记为离线
            print(f"⏭️  设备明确离线: {capture_result['error']}")
            
            # 如果明确是离线设备，根据配置决定是记录还是跳过
            if SKIP_OFFLINE_DEVICES:
                print(f"⏭️  设备离线，直接跳过处理")
                device_info.update({
                    "status": "offline",
                    "summary": {"error": capture_result.get("error", "offline")}
                })
                return device_info, True
            else:
                # 记录离线设备信息
                summary = {
                    "error": "offline",
                    "duration": 0,
                    "frame_count": 0,
                    "sampled_frames": 0,
                    "freeze_count": 0,
                    "max_freeze_dur": 0,
                    "blur_count": 0,
                    "black_count": 0,
                    "snapshots": [],
                    "events": {"freeze": [], "blur": [], "black": []}
                }
                device_info.update({
                    "status": "offline",
                    "error_message": capture_result['error'],
                    "summary": summary
                })
                return device_info, False
        else:  # 其他情况（error或unknown，但没有文件）
            # 显示更详细的错误信息
            status_text = "❓ 设备状态未知" if capture_result["status"] == "unknown" else "⚠️ 设备异常"
            print(f"{status_text}: {capture_result.get('error', '未知错误')}")
            actual_status = capture_result.get("status", "unknown")
            summary = {
                "error": "device_error" if actual_status == "error" else "unknown_status",
                "duration": 0,
                "frame_count": 0,
                "sampled_frames": 0,
                "freeze_count": 0,
                "max_freeze_dur": 0,
                "blur_count": 0,
                "black_count": 0,
                "snapshots": [],
                "events": {"freeze": [], "blur": [], "black": []}
            }
            device_info.update({
                "status": actual_status,
                "error_message": capture_result.get('error', '未知错误'),
                "summary": summary
            })
            return device_info, False
    except Exception as e:
        print(f"❌ 处理设备时发生错误: {url}, 错误: {str(e)}")
        device_info.update({
            "status": "error",
            "error_message": f"处理失败: {str(e)}",
            "summary": {"error": "processing_error"}
        })
        return device_info, False



if __name__ == "__main__":
    main()

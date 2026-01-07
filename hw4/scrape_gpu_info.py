import requests
from bs4 import BeautifulSoup
import json
import time
import re
import csv

BASE_URL = "https://www.techpowerup.com"
LIST_URL = "https://www.techpowerup.com/gpu-specs/?q=rtx"

def get_gpu_links():
    """
    抓取 NVIDIA GPU 列表的連結
    """
    html = requests.get(LIST_URL).text
    soup = BeautifulSoup(html, "html.parser")
    links = []

    # GPU 名稱連結
    for a in soup.select("td a[href*='/gpu-specs/']"):
        href = a.get("href")
        full_link = BASE_URL + href
        if full_link not in links:
            links.append(full_link)

    print(f"抓到 {len(links)} 個 GPU 連結")
    return links


if __name__ == "__main__":
    links = get_gpu_links()
    gpu_data = {}
    for link in links:
        try:
            html = requests.get(link).text
            soup = BeautifulSoup(html, "html.parser")
            name = soup.find("h1", class_="gpudb-name").text.strip()
            content = soup.find("div", class_="desc p").text.strip()
            print(name)
            gpu_data[name] = content
        except Exception as e:
            print(f"抓取 {link} 時發生錯誤: {e}")
        time.sleep(20)

    with open("gpu_data3.csv", "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        # 寫入標題列
        writer.writerow(["GPU Name", "Description"])

        # 寫入資料
        for name, description in gpu_data.items():
            writer.writerow([name, description])

        print("已成功寫入 gpu_data.csv")
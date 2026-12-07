"""Print the generated report and sheets with local Chromium."""
import os
import re
from pathlib import Path

from playwright.sync_api import sync_playwright
from audit import HERE,dump

chrome=os.environ.get("PORTFOLIORL_CHROME","/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
pages={}
with sync_playwright() as playwright:
    args={"headless":True}
    if Path(chrome).is_file():
        args["executable_path"]=chrome
    browser=playwright.chromium.launch(**args)
    page=browser.new_page()
    for name in ("research-report","executive-summary","technical-specification","research-progression"):
        page.goto((HERE/f"{name}.html").as_uri(),wait_until="load")
        page.evaluate("document.fonts.ready")
        assert page.locator("img").evaluate_all("(imgs)=>imgs.every(i=>i.complete && i.naturalWidth>0)")
        target=HERE/f"{name}.pdf"
        page.pdf(path=target,print_background=True,prefer_css_page_size=True,display_header_footer=True,
                 header_template="<div></div>",
                 footer_template='<div style="font:9px Arial;color:#53667a;width:100%;padding:0 17mm;display:flex;justify-content:space-between"><span>PortfolioRL · F3 research</span><span class="pageNumber"></span></div>')
        pages[name]=len(re.findall(rb"/Type\s*/Page\b",target.read_bytes()))
    browser.close()
dump(HERE/"source-data/pdf-page-counts.json",pages)
print(pages)

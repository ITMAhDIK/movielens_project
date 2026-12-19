(() => {
const $=id=>document.getElementById(id);
const fmt=(n,d=0)=>n==null||!Number.isFinite(Number(n))?"—":Number(n).toLocaleString("fa-IR",{maximumFractionDigits:d,minimumFractionDigits:d});
const money=n=>n==null?"—":"£"+fmt(n);
const pct=n=>n==null?"—":(Number(n)*100).toLocaleString("fa-IR",{maximumFractionDigits:1,minimumFractionDigits:1})+"٪";
const colors=["#78e0c3","#7aa8ff","#e8b56e","#c39bfa","#ed8e8e","#7dc6d8"];
let charts={},data=null;
const countryNames={"United Kingdom":"بریتانیا","EIRE":"ایرلند","Germany":"آلمان","France":"فرانسه","Spain":"اسپانیا","Netherlands":"هلند","Belgium":"بلژیک","Switzerland":"سوئیس","Portugal":"پرتغال","Australia":"استرالیا","Norway":"نروژ","Italy":"ایتالیا","Channel Islands":"جزایر مانش","Cyprus":"قبرس","Sweden":"سوئد","Finland":"فنلاند","Denmark":"دانمارک","Japan":"ژاپن","Austria":"اتریش","Greece":"یونان","USA":"ایالات متحده"};
const featureNames={"recency_days":"تازگی خرید","frequency":"تعداد خرید","monetary_gbp":"ارزش پولی","avg_order_value":"میانگین ارزش سفارش","customer_tenure_days":"مدت سابقه مشتری","invoice_count":"تعداد فاکتور","total_spend":"مجموع هزینه","days_since_last_purchase":"روز از آخرین خرید"};
function esc(v){return String(v??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));}
function faDate(value){if(!value)return "";const d=new Date(value);return Number.isNaN(d.getTime())?String(value):new Intl.DateTimeFormat("fa-IR",{year:"numeric",month:"long",day:"numeric",timeZone:"UTC"}).format(d);}
function chart(id,cfg){if(!window.Chart||!$(id))return;if(charts[id])charts[id].destroy();charts[id]=new Chart($(id),{...cfg,options:{...cfg.options,locale:"fa-IR",plugins:{...cfg.options?.plugins,legend:{...cfg.options?.plugins?.legend,rtl:true,textDirection:"rtl",labels:{...cfg.options?.plugins?.legend?.labels,font:{family:"Vazirmatn",size:11}}}},scales:Object.fromEntries(Object.entries(cfg.options?.scales||{}).map(([k,v])=>[k,{...v,ticks:{...v.ticks,font:{family:"Vazirmatn",size:10}}}]))}});}
const base={responsive:true,maintainAspectRatio:false,plugins:{legend:{labels:{color:"#91a3b8",boxWidth:9,font:{family:"Vazirmatn",size:10}}}},scales:{x:{ticks:{color:"#7d90a8",font:{family:"Vazirmatn",size:9}},grid:{color:"#203047"}},y:{ticks:{color:"#7d90a8",font:{family:"Vazirmatn",size:9}},grid:{color:"#203047"}}}};
function overview(d){
const a=d.audit||{};
$("metric-rows").textContent=fmt(a.raw_rows);$("metric-customers").textContent=fmt(a.customers);$("metric-invoices").textContent=fmt(a.invoices);$("metric-revenue").textContent=money(a.gross_positive_revenue_gbp);if($("hero-customers"))$("hero-customers").textContent=fmt(a.customers);if($("hero-products"))$("hero-products").textContent=fmt(a.products);if($("hero-invoices"))$("hero-invoices").textContent=fmt(a.invoices);
$("updated-at").textContent="آخرین به‌روزرسانی: "+faDate(d.generated_at_utc);
const m=d.monthly_sales||[],c=d.top_countries||[];
chart("revenue-chart",{type:"line",data:{labels:m.map(x=>{const z=String(x.Month||"");return z.length>=7?faDate(z.slice(0,7)+"-01"):z;}),datasets:[{label:"درآمد",data:m.map(x=>x.Revenue),borderColor:"#78e0c3",backgroundColor:"#78e0c31c",fill:true,tension:.3,pointRadius:2}]},options:{...base,plugins:{legend:{display:false}},scales:{...base.scales,x:{...base.scales.x,ticks:{...base.scales.x.ticks,maxTicksLimit:8}}}}});
chart("country-chart",{type:"bar",data:{labels:c.slice(0,10).map(x=>countryNames[x.Country]||x.Country),datasets:[{label:"درآمد",data:c.slice(0,10).map(x=>x.Revenue),backgroundColor:colors[0],borderRadius:4,barThickness:10}]},options:{...base,indexAxis:"y",plugins:{legend:{display:false}},scales:{x:{...base.scales.x, reverse:true},y:{...base.scales.y,grid:{display:false}}}}});
$("top-products-body").innerHTML=(d.top_products||[]).slice(0,10).map(p=>"<tr><td>"+esc(p.StockCode)+"</td><td>"+esc(p.Description||"—")+"</td><td>"+fmt(p.Units)+"</td><td>"+money(p.Revenue)+"</td></tr>").join("")||'<tr><td colspan="4" class="empty">اطلاعاتی برای نمایش وجود ندارد.</td></tr>';
}
function customers(d){
const s=d.modeling?.segmentation||{},cs=s.clusters||[];
$("cluster-k").textContent=s.selected_k??"—";$("cluster-score").textContent=s.silhouette==null?"—":fmt(s.silhouette,3);$("cluster-count").textContent=fmt(s.customers);
$("clusters-body").innerHTML=cs.map(c=>"<tr><td>"+esc(c.Segment)+"</td><td>"+fmt(c.Customers)+"</td><td>"+fmt(c.AvgRecencyDays,1)+" روز</td><td>"+fmt(c.AvgFrequency,1)+"</td><td>"+money(c.AvgMonetaryGBP)+"</td></tr>").join("")||'<tr><td colspan="5" class="empty">اطلاعات بخش‌بندی در دسترس نیست.</td></tr>';
chart("cluster-chart",{type:"doughnut",data:{labels:cs.map(c=>c.Segment),datasets:[{data:cs.map(c=>c.Customers),backgroundColor:colors,borderColor:"#111c2d",borderWidth:4}]},options:{responsive:true,maintainAspectRatio:false,cutout:"66%",plugins:{legend:{position:"left",labels:{color:"#a4b4c7",padding:14,font:{family:"Vazirmatn",size:10}}}}}});
}
function prediction(d){
const p=d.modeling?.prediction||{},c=p.classification||{},r=p.regression||{};
$("churn-f1").textContent=c.f1==null?"—":fmt(c.f1,3);
["auc","precision","recall","accuracy"].forEach(k=>$("churn-"+k).textContent=c[k]==null?"—":fmt(c[k],3));
$("classification-window").textContent=c.status==="ok"?"نقطه برش آزمون: "+faDate(c.test_cutoff)+" · "+fmt(c.test_rows)+" مشتری · افق "+fmt(c.label_horizon_days)+" روزه":"ارزیابی زمانی مدل طبقه‌بندی در دسترس نیست.";
$("revenue-mae").textContent=r.mae_gbp==null?"—":money(r.mae_gbp);$("revenue-rmse").textContent=r.rmse_gbp==null?"—":money(r.rmse_gbp);$("revenue-r2").textContent=r.r2==null?"—":fmt(r.r2,3);$("revenue-baseline").textContent=r.baseline_mae_gbp==null?"—":money(r.baseline_mae_gbp);
$("regression-window").textContent=r.status==="ok"?"نقطه برش آزمون: "+faDate(r.test_cutoff)+" · "+fmt(r.test_rows)+" مشتری · افق "+fmt(r.label_horizon_days)+" روزه":"ارزیابی زمانی مدل رگرسیون در دسترس نیست.";
const fi=c.feature_importance||[];
chart("importance-chart",{type:"bar",data:{labels:fi.map(x=>featureNames[x.feature]||x.feature),datasets:[{label:"اهمیت ویژگی",data:fi.map(x=>x.importance),backgroundColor:"#7aa8ff",borderRadius:4,barThickness:17}]},options:{...base,indexAxis:"y",plugins:{legend:{display:false}},scales:{x:{...base.scales.x,beginAtZero:true},y:{...base.scales.y,grid:{display:false}}}}});
}
function basket(d){
const b=d.modeling?.basket||{},rs=b.rules||[];
$("basket-count").textContent=fmt(b.baskets);$("itemset-count").textContent=fmt(b.frequent_itemsets);$("rule-count").textContent=fmt(rs.length);
$("rules-body").innerHTML=rs.map(r=>"<tr><td>"+r.antecedents.map(esc).join("، ")+"</td><td>"+r.consequents.map(esc).join("، ")+"</td><td>"+pct(r.support)+"</td><td>"+pct(r.confidence)+"</td><td><b>"+fmt(r.lift,2)+"</b></td></tr>").join("")||'<tr><td colspan="5" class="empty">قواعد وابستگی واجد شرایطی پیدا نشد.</td></tr>';
}
function recommendations(d){
const items=d.modeling?.recommendations?.items||[],input=$("product-search"),result=$("recommendation-results");
function render(){const q=input.value.trim().toLowerCase(),matches=items.filter(x=>String(x.stock_code).toLowerCase().includes(q)||String(x.description).toLowerCase().includes(q)).slice(0,12);
$("finder-hint").textContent=q?fmt(matches.length)+" محصول منطبق با جست‌وجو":"محصولی از فهرست را جست‌وجو کنید.";
result.innerHTML=matches.map(x=>'<article class="recommendation-card"><h3>'+esc(x.description)+'</h3><div class="sku">کد کالا '+esc(x.stock_code)+' · '+fmt(x.invoice_count)+' فاکتور</div>'+(x.recommendations||[]).map((r,i)=>'<div class="recommendation-item"><span>'+fmt(i+1)+'. '+esc(r.description)+' <small>('+esc(r.stock_code)+')</small></span><b>'+fmt(r.co_invoices)+'</b></div>').join("")+'</article>').join("")||'<div class="empty-card">محصولی با این مشخصات پیدا نشد.</div>';
}
input.addEventListener("input",render);render();
}
function textAnalysis(d){const t=d.modeling?.text_analysis||{},c=t.clusters||{};$("text-products").textContent=fmt(t.products_analyzed);$("text-vocab").textContent=fmt(t.vocabulary_size);$("text-svd").textContent=fmt(t.svd_components);$("text-variance").textContent=t.explained_variance_ratio==null?"—":pct(t.explained_variance_ratio);const profiles=c.profiles||[];$("text-clusters-body").innerHTML=profiles.map(x=>"<tr><td>"+fmt(x.Cluster)+"</td><td>"+fmt(x.Products)+"</td><td>"+fmt(x.MeanInvoiceCount,1)+"</td></tr>").join("")||'<tr><td colspan="3" class="empty">پروفایل خوشه متنی در دسترس نیست.</td></tr>';const rows=[];(t.recommendations||[]).slice(0,15).forEach(item=>(item.recommendations||[]).slice(0,3).forEach(rec=>rows.push("<tr><td>"+esc(item.description)+" <small>("+esc(item.stock_code)+")</small></td><td>"+esc(rec.description)+" <small>("+esc(rec.stock_code)+")</small></td><td>"+fmt(rec.similarity,3)+"</td></tr>')));$("text-recommendations-body").innerHTML=rows.join("")||'<tr><td colspan="3" class="empty">پیشنهاد متنی در دسترس نیست.</td></tr>';}
function activate(v){document.querySelectorAll(".view").forEach(e=>e.classList.toggle("active",e.id==="view-"+v));document.querySelectorAll(".nav-link").forEach(e=>e.classList.toggle("active",e.dataset.view===v));if(location.hash!=="#"+v)history.replaceState(null,"","#"+v);}
document.querySelectorAll(".nav-link").forEach(a=>a.addEventListener("click",e=>{e.preventDefault();activate(a.dataset.view);}));
window.addEventListener("hashchange",()=>{const v=location.hash.slice(1);if($("view-"+v))activate(v);});
fetch("data/dashboard.json").then(r=>{if(!r.ok)throw Error("فایل داده داشبورد ساخته نشده است");return r.json();}).then(d=>{data=d;overview(d);customers(d);prediction(d);basket(d);recommendations(d);textAnalysis(d);$("footer-data-state").textContent="داده‌های خط لوله با موفقیت بارگذاری شدند";}).catch(e=>{console.warn(e);$("footer-data-state").textContent="در انتظار آماده‌سازی داده‌های تحلیل";});
const initial=location.hash.slice(1);if(initial&&$("view-"+initial))activate(initial);
})();
import numpy
import matplotlib.pyplot as plt
from pylab import mpl
from scipy import stats
import pandas as pd
import seaborn as sns
import matplotlib.style as style
from IPython.core.display import HTML
import numpy as np
import time
#我有一个实时运行的程序，具有可变帧率，例如可以是15 fps，可以是60fps。我希望事件平均每5秒发生一次。每一帧，我想调用一个函数，它将自上一帧开始的时间作为输入，并且在调用它的过程中每5秒钟平均返回一次True。我想与泊松分布有关...我该怎么做？
#这真的取决于你想要使用的发行版，你指定的只是平均值。我想，就像你说的那样，希望Poisson分布能够很好地满足你的需求，
# 但你也可以在标题中加入“均匀随机变量”，这是一个不同的分布，无论如何我们只能选择前者。
# 因此，如果泊松分布是您想要的，您可以使用累积密度函数非常容易地生成样本。
# 只需遵循这里的伪代码：生成Poisson RVs，5秒是lambda的值。我们称这个函数为Poisson_RN（）。 此时的算法非常简单。

def work5():
  time = stats.poisson.rvs(mu=5000, size=1)
  time = time[0]
  # 程序随机睡眠time毫秒后，调用方法
  sleep(time)
  return True


#生成服从\lambda=50的泊松分布随机数100个
# 设置random_state时，每次生成的随机数一样。不设置或为None时，多次生成的随机数不一样
sample = stats.poisson.rvs(mu=50, size=100, random_state=3)
# print(sample)

#例子：交通流的预测、一定时间内，到车站等候公交汽车的人数等

#生成大小为1000的符合P(1)的泊松分布的样本集

s = numpy.random.poisson(lam=1,size=1000)

#计算泊松分布P(1)的PMF

x=range(11)

p=stats.poisson.pmf(x, mu=1)

#统计可视化
#比较λ=2的泊松分布的真实概率质量和10000次随机抽样的结果
#我估计x是时间间隔t的个数
x=range(11)
#t是一组随机数据，类似上面的sample，是10000个，mu为2的大小符合possion分布的数据，displot是从10000个数据中再采样生成
t= stats.poisson.rvs(2,size=10000)

p=stats.poisson.pmf(x, 2)
print(p)
fig, ax= plt.subplots(1, 1)
#bins是横轴坐标的最大值，纵轴是頻数(数据出现的概率)  distplot:也有核函数密度估计图
sns.distplot(t,bins=10,hist_kws={'density':True}, kde=False,label = 'Distplot from 10000 samples')

sns.scatterplot(x,p,color='purple')

sns.lineplot(x,p,color='purple',label='True mass density')

plt.title('Poisson distribution')
plt.show()
plt.legend()



#PLOTTING CONFIG 绘图配置
#matplotlib inline
style.use('fivethirtyeight')
plt.rcParams['figure.figsize']=(14,7)
plt.figure(dpi=100)

#PDF 绘制泊松分布的概率密度函数
plt.bar(left=np.arange(20),height=(stats.poisson.pmf(np.arange(20),mu=5)),width=0.75,alpha=0.75)

#CDF 绘制泊松分布的累计概率曲线
plt.plot(np.arange(20),stats.poisson.cdf(np.arange(20),mu=2),color="#fc4f30")

#LEGEND 图例
plt.text(x=8,y=0.45,s="pmf(poisson)",alpha=0.75,weight="bold",color="#008fd5")
plt.text(x=8.5,y=0.9,s="cdf",rotation=.75,weight="bold",color="#fc4f30")
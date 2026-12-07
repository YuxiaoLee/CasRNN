data(idx,:) = zeros(1,366);
amp = data(:,1:183);
phi = (data(:,184:end) + pi)/2/pi;

loss1 = abs(abs(amp(:,1:61) - amp(:,123:end))/2 - amp(:,62:122));
loss2 = (mod(phi(:,1:61)-phi(:,123:end),1) + mod(phi(:,62:122)-phi(:,1:61)-1/4,1));

loss = loss1 + loss2;
loss = min(loss')';

[v, idx] = min(loss);

loss = loss1 + loss2;
loss = loss(idx,:);
[~,pos] = min(loss);

wl = linspace(600,1200,61);
subplot(1,3,1)
imshow(img(:,:,idx))
subplot(1,3,2)
hold on
for i = 1:3
    plot(wl, amp(idx,(i-1)*61+1:i*61),'LineWidth',3);
end
plot(wl(pos)*ones(1,2), linspace(0,1,2),'k','LineWidth',3)
xlabel('wavelength(nm)')
ylabel('amplitude');
xlim([wl(pos)-50, wl(pos)+50])
legend('xx','xy','yy')
set(gca,'FontSize',30)
hold off

subplot(1,3,3)
hold on
for i = 1:3
    plot(linspace(600,1200,61), phi(idx,(i-1)*61+1:i*61),'LineWidth',3);
end
plot(wl(pos)*ones(1,10), linspace(0,1,10),'k','LineWidth',3)
xlabel('wavelength(nm)')
ylabel('phase');
xlim([wl(pos)-50, wl(pos)+50])
legend('xx','xy','yy')
set(gca,'FontSize',30)
hold off
sgtitle(['img = ',num2str(idx)])
set(gca,'FontSize',30)
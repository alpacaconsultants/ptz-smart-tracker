/// <reference path="./.sst/platform/config.d.ts" />

// SST app "headcam": the phone page + WebRTC handshake relay for Smart
// Tracker's `--camera web` mode. Deliberately a SEPARATE SST app with its own
// state; nothing here touches any other app.
//
//   https://headcam.alpacaconsultants.com/        phone page (S3 + CloudFront)
//   https://headcam.alpacaconsultants.com/api/... relay (Lambda function URL + DynamoDB TTL)
//
// Self-host: set HEADCAM_DOMAIN to a domain in one of your Route 53 zones,
// `npx sst deploy --stage prod`, then run the tracker with HEADCAM_RELAY=https://<domain>.
export default $config({
  app(input) {
    return {
      name: 'headcam',
      home: 'aws',
      removal: input?.stage === 'prod' ? 'retain' : 'remove',
      providers: { aws: { region: 'ap-southeast-1' } },
    };
  },
  async run() {
    const domain = process.env.HEADCAM_DOMAIN ?? 'headcam.alpacaconsultants.com';

    const rooms = new sst.aws.Dynamo('Rooms', {
      fields: { pk: 'string', sk: 'string' },
      primaryIndex: { hashKey: 'pk', rangeKey: 'sk' },
      ttl: 'expires',
    });

    const router = new sst.aws.Router('Headcam', {
      domain: { name: domain, dns: sst.aws.dns() },
    });

    new sst.aws.StaticSite('Page', {
      path: 'site',
      router: { instance: router },
    });

    new sst.aws.Function('Relay', {
      handler: 'relay/handler.handler',
      runtime: 'nodejs22.x',
      memory: '128 MB',
      timeout: '5 seconds',
      concurrency: { reserved: 5 }, // cost/abuse cap: at most 5 relay calls in flight
      link: [rooms],
      environment: { TABLE: rooms.name },
      url: {
        router: { instance: router, path: '/api' },
        // CORS only for the page's own origin (SST's default would be "*")
        cors: { allowOrigins: [`https://${domain}`], allowMethods: ['GET', 'POST'], allowHeaders: ['content-type'], maxAge: '10 minutes' },
      },
    });

    return { url: router.url };
  },
});
